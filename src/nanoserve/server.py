"""An OpenAI-compatible HTTP server (``/v1/completions``, ``/v1/chat/completions``).

The engine is synchronous and single-threaded; it runs in a background thread
that loops over ``step()``.  HTTP handlers live on an asyncio loop: they hand
new requests to the engine thread through a locked inbox and receive outputs
through per-request ``asyncio.Queue`` objects, filled with
``call_soon_threadsafe``.  PyTorch releases the GIL inside its kernels, so
the event loop keeps accepting connections and streaming tokens while the
model runs.  A client that disconnects has its request aborted, which frees
its KV cache blocks at the next step.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from aiohttp import web

from .engine import LLMEngine, RequestOutput
from .sampling import SamplingParams
from .tools import ToolCall, ToolCallStream, parse_tool_calls


class AsyncEngine:
    """Drives an :class:`LLMEngine` from a thread; streams results to coroutines."""

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._inbox: list[tuple[str, list[int], SamplingParams]] = []
        self._aborts: list[str] = []
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue[Any]]] = {}
        self._wake = threading.Event()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="nanoserve-engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def shutdown(self) -> None:
        self._stopped = True
        self._wake.set()
        self._thread.join(timeout=10)

    async def generate(
        self, prompt_ids: list[int], params: SamplingParams, request_id: str
    ) -> AsyncIterator[RequestOutput]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        with self._lock:
            self._streams[request_id] = (loop, queue)
            self._inbox.append((request_id, prompt_ids, params))
        self._wake.set()
        done = False
        try:
            while True:
                item = await queue.get()
                if isinstance(item, BaseException):
                    done = True
                    raise item
                done = item.finished
                yield item
                if done:
                    return
        finally:
            if not done:
                self.abort(request_id)

    def abort(self, request_id: str) -> None:
        with self._lock:
            self._streams.pop(request_id, None)
            self._aborts.append(request_id)
        self._wake.set()

    def _deliver(self, request_id: str, item: RequestOutput | BaseException) -> None:
        with self._lock:
            final = isinstance(item, BaseException) or item.finished
            target = self._streams.pop(request_id, None) if final else self._streams.get(request_id)
        if target is not None:
            loop, queue = target
            with contextlib.suppress(RuntimeError):  # the loop may be closing
                loop.call_soon_threadsafe(queue.put_nowait, item)

    def _run(self) -> None:
        engine = self.engine
        while not self._stopped:
            with self._lock:
                inbox, self._inbox = self._inbox, []
                aborts, self._aborts = self._aborts, []
            for request_id in aborts:
                engine.abort_request(request_id)
            for request_id, prompt_ids, params in inbox:
                try:
                    engine.add_request(prompt_ids, params, request_id)
                except ValueError as exc:
                    self._deliver(request_id, exc)
            if not engine.has_unfinished_requests():
                self._wake.wait()
                self._wake.clear()
                continue
            try:
                outputs = engine.step()
            except Exception as exc:  # fail everything in flight, keep serving
                for request_id in list(engine.requests):
                    engine.abort_request(request_id)
                    self._deliver(request_id, RuntimeError(f"engine step failed: {exc!r}"))
                continue
            for out in outputs:
                self._deliver(out.request_id, out)


# -- request parsing ---------------------------------------------------------


class BadRequest(Exception):
    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


def _error(
    status: int, message: str, param: str | None = None, kind: str = "invalid_request_error"
) -> web.Response:
    body = {"error": {"message": message, "type": kind, "param": param, "code": None}}
    return web.json_response(body, status=status)


def _get(body: dict[str, Any], key: str, default: Any, kind: type | tuple[type, ...]) -> Any:
    value = body.get(key)
    if value is None:
        return default
    if isinstance(value, bool) and kind is not bool:
        raise BadRequest(f"{key} must be a number", key)
    if not isinstance(value, kind):
        raise BadRequest(f"invalid type for {key}", key)
    return value


def sampling_params(
    body: dict[str, Any], default_max_tokens: int, *, chat: bool = False
) -> tuple[SamplingParams, int]:
    """Translate OpenAI request fields into ``(SamplingParams, n)``."""
    for key in ("presence_penalty", "frequency_penalty"):
        if body.get(key):
            raise BadRequest(f"{key} is not supported by nanoserve", key)
    unsupported = ["logprobs", "top_logprobs", "echo", "best_of", "logit_bias", "suffix"]
    if not chat:
        unsupported.append("tools")
    for key in unsupported:
        if body.get(key):
            raise BadRequest(f"{key} is not supported by nanoserve", key)
    n = _get(body, "n", 1, int)
    if not 1 <= n <= 16:
        raise BadRequest("n must be between 1 and 16", "n")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise BadRequest("stop must be a string or a list of strings", "stop")
    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = default_max_tokens
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise BadRequest("max_tokens must be a positive integer", "max_tokens")
    try:
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=float(_get(body, "temperature", 1.0, (int, float))),
            top_p=float(_get(body, "top_p", 1.0, (int, float))),
            top_k=_get(body, "top_k", -1, int),
            min_p=float(_get(body, "min_p", 0.0, (int, float))),
            seed=_get(body, "seed", None, int),
            stop=stop,
            stop_token_ids=list(_get(body, "stop_token_ids", [], list)),
            ignore_eos=bool(_get(body, "ignore_eos", False, bool)),
            skip_special_tokens=bool(_get(body, "skip_special_tokens", True, bool)),
            include_stop_str_in_output=bool(_get(body, "include_stop_str_in_output", False, bool)),
        )
    except ValueError as exc:
        raise BadRequest(str(exc)) from None
    return params, n


def _with_seed(params: SamplingParams, index: int) -> SamplingParams:
    """Choice ``index`` of a seeded request with ``n > 1`` gets its own seed."""
    if params.seed is None or index == 0:
        return params
    return dataclasses.replace(params, seed=params.seed + index)


# -- histograms for /metrics -------------------------------------------------


class Histogram:
    BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)

    def __init__(self, name: str, help_text: str) -> None:
        self.name, self.help = name, help_text
        self.counts = [0] * len(self.BUCKETS)
        self.total = 0
        self.sum = 0.0

    def observe(self, value: float) -> None:
        self.total += 1
        self.sum += value
        for i, bound in enumerate(self.BUCKETS):
            if value <= bound:
                self.counts[i] += 1

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        for bound, count in zip(self.BUCKETS, self.counts, strict=True):
            lines.append(f'{self.name}_bucket{{le="{bound}"}} {count}')
        lines.append(f'{self.name}_bucket{{le="+Inf"}} {self.total}')
        lines.append(f"{self.name}_sum {self.sum:.6f}")
        lines.append(f"{self.name}_count {self.total}")
        return lines


# -- the app -----------------------------------------------------------------


class OpenAIServer:
    def __init__(self, engine: AsyncEngine, model_name: str) -> None:
        self.engine = engine
        self.model_name = model_name
        self.created = int(time.time())
        self.ttft = Histogram("nanoserve_time_to_first_token_seconds", "Time to first token.")
        self.latency = Histogram("nanoserve_e2e_request_latency_seconds", "Request latency.")
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.add_routes(
            [
                web.get("/health", self.health),
                web.get("/metrics", self.metrics),
                web.get("/v1/models", self.models),
                web.post("/v1/completions", self.completions),
                web.post("/v1/chat/completions", self.chat_completions),
            ]
        )

    @property
    def _engine(self) -> LLMEngine:
        return self.engine.engine

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def models(self, request: web.Request) -> web.Response:
        card = {
            "id": self.model_name,
            "object": "model",
            "created": self.created,
            "owned_by": "nanoserve",
            "max_model_len": self._engine.max_model_len,
        }
        return web.json_response({"object": "list", "data": [card]})

    async def metrics(self, request: web.Request) -> web.Response:
        snap = self._engine.snapshot()
        rows = [
            ("requests_running", "gauge", "Requests in the running batch.", snap["running"]),
            ("requests_waiting", "gauge", "Requests waiting to be scheduled.", snap["waiting"]),
            (
                "kv_cache_usage_ratio",
                "gauge",
                "Fraction of KV blocks in use.",
                snap["kv_cache_usage"],
            ),
            (
                "prefix_cache_queries_total",
                "counter",
                "Prompt tokens looked up in the prefix cache.",
                snap["prefix_cache_queries"],
            ),
            (
                "prefix_cache_hits_total",
                "counter",
                "Prompt tokens served by the prefix cache.",
                snap["prefix_cache_hits"],
            ),
            (
                "preemptions_total",
                "counter",
                "Requests preempted for lack of KV cache.",
                snap["preemptions"],
            ),
            ("prompt_tokens_total", "counter", "Prompt tokens computed.", snap["prompt_tokens"]),
            ("generation_tokens_total", "counter", "Tokens generated.", snap["generation_tokens"]),
            (
                "spec_decode_draft_tokens_total",
                "counter",
                "Draft tokens proposed.",
                snap["spec_proposed"],
            ),
            (
                "spec_decode_accepted_tokens_total",
                "counter",
                "Draft tokens accepted.",
                snap["spec_accepted"],
            ),
        ]
        lines = []
        for name, kind, help_text, value in rows:
            lines += [
                f"# HELP nanoserve_{name} {help_text}",
                f"# TYPE nanoserve_{name} {kind}",
                f"nanoserve_{name} {value}",
            ]
        lines += self.ttft.render() + self.latency.render()
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    # -- shared machinery ---------------------------------------------------

    def _check_model(self, body: dict[str, Any]) -> None:
        model = body.get("model")
        if model is not None and model != self.model_name:
            raise BadRequest(
                f"model {model!r} is not served here; use {self.model_name!r}", "model"
            )

    def _check_prompt(self, ids: list[int]) -> None:
        limit = self._engine.max_model_len
        if not ids:
            raise BadRequest("the prompt is empty", "prompt")
        if len(ids) >= limit:
            raise BadRequest(
                f"this model's maximum context length is {limit} tokens; the prompt has {len(ids)}",
                "prompt",
            )
        vocab = self._engine.model_config.vocab_size
        if any(not 0 <= t < vocab for t in ids):
            raise BadRequest("prompt contains token ids outside the vocabulary", "prompt")

    def _observe(self, out: RequestOutput) -> None:
        m = out.metrics
        if "first_token_time" in m:
            self.ttft.observe(m["first_token_time"] - m["arrival_time"])
        if "finish_time" in m:
            self.latency.observe(m["finish_time"] - m["arrival_time"])

    async def _fan_in(
        self, jobs: Sequence[tuple[int, list[int], SamplingParams]], base_id: str
    ) -> AsyncIterator[tuple[int, RequestOutput]]:
        """Run several engine requests at once; yield ``(choice index, output)`` as they come."""
        queue: asyncio.Queue[Any] = asyncio.Queue()

        async def pump(index: int, ids: list[int], params: SamplingParams) -> None:
            try:
                async for out in self.engine.generate(ids, params, f"{base_id}-{index}"):
                    await queue.put((index, out))
            except BaseException as exc:
                await queue.put(exc)
                raise

        tasks = [asyncio.create_task(pump(*job)) for job in jobs]
        try:
            remaining = len(jobs)
            while remaining:
                item = await queue.get()
                if isinstance(item, BaseException):
                    raise item
                index, out = item
                if out.finished:
                    remaining -= 1
                    self._observe(out)
                yield index, out
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _usage(
        prompt_lens: Sequence[int], outputs: Sequence[RequestOutput], cached: int
    ) -> dict[str, Any]:
        prompt = sum(prompt_lens)
        completion = sum(len(o.token_ids) for o in outputs)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        }

    @staticmethod
    async def _sse_start(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        await response.prepare(request)
        return response

    @staticmethod
    async def _sse(response: web.StreamResponse, payload: dict[str, Any] | str) -> None:
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        await response.write(f"data: {data}\n\n".encode())

    async def _body(self, request: web.Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BadRequest("the request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise BadRequest("the request body must be a JSON object")
        self._check_model(body)
        return body

    # -- /v1/completions ----------------------------------------------------

    def _prompts(self, prompt: Any) -> list[list[int]]:
        tokenizer = self._engine.tokenizer
        single_ids = isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt)
        if isinstance(prompt, str) or single_ids:
            prompt = [prompt]
        if not isinstance(prompt, list) or not prompt:
            raise BadRequest("prompt must be a string, a list of strings, or token ids", "prompt")
        out = []
        for p in prompt:
            if isinstance(p, str):
                if tokenizer is None:
                    raise BadRequest("this server has no tokenizer: send token ids", "prompt")
                ids = tokenizer.encode(p)
            elif isinstance(p, list) and all(isinstance(t, int) for t in p):
                ids = list(p)
            else:
                raise BadRequest("invalid prompt", "prompt")
            self._check_prompt(ids)
            out.append(ids)
        return out

    async def completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await self._body(request)
            prompts = self._prompts(body.get("prompt"))
            params, n = sampling_params(body, default_max_tokens=16)
        except BadRequest as exc:
            return _error(400, str(exc), exc.param)
        base_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        jobs = [
            (p * n + i, ids, _with_seed(params, i))
            for p, ids in enumerate(prompts)
            for i in range(n)
        ]
        prompt_lens = [len(ids) for ids in prompts]

        def chunk(index: int, text: str, finish: str | None) -> dict[str, Any]:
            return {
                "id": base_id,
                "object": "text_completion",
                "created": created,
                "model": self.model_name,
                "choices": [
                    {"index": index, "text": text, "logprobs": None, "finish_reason": finish}
                ],
            }

        if body.get("stream"):
            response = await self._sse_start(request)
            finals: dict[int, RequestOutput] = {}
            try:
                async for index, out in self._fan_in(jobs, base_id):
                    if out.new_text or out.finished:
                        await self._sse(
                            response,
                            chunk(index, out.new_text, out.finish_reason if out.finished else None),
                        )
                    if out.finished:
                        finals[index] = out
            except (ValueError, RuntimeError) as exc:
                await self._sse(response, {"error": {"message": str(exc), "type": "server_error"}})
                return response
            if (body.get("stream_options") or {}).get("include_usage"):
                cached = sum(finals[p * n].num_cached_tokens for p in range(len(prompts)))
                usage = self._usage(prompt_lens, list(finals.values()), cached)
                await self._sse(
                    response,
                    {
                        "id": base_id,
                        "object": "text_completion",
                        "created": created,
                        "model": self.model_name,
                        "choices": [],
                        "usage": usage,
                    },
                )
            await self._sse(response, "[DONE]")
            return response

        results: dict[int, RequestOutput] = {}
        try:
            async for index, out in self._fan_in(jobs, base_id):
                if out.finished:
                    results[index] = out
        except (ValueError, RuntimeError) as exc:
            return _error(500, str(exc), kind="server_error")
        choices = [
            {
                "index": i,
                "text": results[i].text,
                "logprobs": None,
                "finish_reason": results[i].finish_reason,
            }
            for i in sorted(results)
        ]
        cached = sum(results[p * n].num_cached_tokens for p in range(len(prompts)))
        return web.json_response(
            {
                "id": base_id,
                "object": "text_completion",
                "created": created,
                "model": self.model_name,
                "choices": choices,
                "usage": self._usage(prompt_lens, list(results.values()), cached),
            }
        )

    # -- /v1/chat/completions -----------------------------------------------

    @staticmethod
    def _tools(body: dict[str, Any]) -> list[dict[str, Any]] | None:
        """The request's tool schemas, or ``None`` if the model must not call tools."""
        tools = body.get("tools")
        if not tools:
            return None
        if not isinstance(tools, list) or not all(
            isinstance(t, dict)
            and t.get("type") == "function"
            and isinstance(t.get("function"), dict)
            and isinstance(t["function"].get("name"), str)
            for t in tools
        ):
            raise BadRequest(
                'tools must be a list of {"type": "function", "function": {...}}', "tools"
            )
        choice = body.get("tool_choice", "auto")
        if choice == "none":
            return None
        if choice != "auto":
            raise BadRequest(
                "nanoserve supports tool_choice 'auto' and 'none' (it cannot force a call)",
                "tool_choice",
            )
        return tools

    def _chat_prompt(
        self, body: dict[str, Any], tools: list[dict[str, Any]] | None = None
    ) -> list[int]:
        tokenizer = self._engine.tokenizer
        if tokenizer is None or not tokenizer.chat_template:
            raise BadRequest("this model has no chat template; use /v1/completions")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a non-empty list", "messages")
        normalized = []
        for m in messages:
            if not isinstance(m, dict) or "role" not in m:
                raise BadRequest("each message needs a role", "messages")
            content = m.get("content")
            if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
                if any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
                    raise BadRequest("only text content parts are supported", "messages")
                content = "".join(p.get("text", "") for p in content)
            message = {**m, "content": content if content is not None else ""}
            if isinstance(m.get("tool_calls"), list):
                message["tool_calls"] = [_template_tool_call(c) for c in m["tool_calls"]]
            normalized.append(message)
        try:
            ids = tokenizer.encode_chat(normalized, add_generation_prompt=True, tools=tools)
        except Exception as exc:  # template errors come from user-supplied messages
            raise BadRequest(f"could not apply the chat template: {exc}", "messages") from None
        self._check_prompt(ids)
        return ids

    async def chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await self._body(request)
            tools = self._tools(body)
            ids = self._chat_prompt(body, tools)
            params, n = sampling_params(body, self._engine.max_model_len - len(ids), chat=True)
        except BadRequest as exc:
            return _error(400, str(exc), exc.param)
        base_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        jobs = [(i, ids, _with_seed(params, i)) for i in range(n)]

        def chunk(index: int, delta: dict[str, Any], finish: str | None) -> dict[str, Any]:
            return {
                "id": base_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_name,
                "choices": [
                    {"index": index, "delta": delta, "logprobs": None, "finish_reason": finish}
                ],
            }

        if body.get("stream"):
            response = await self._sse_start(request)
            for i in range(n):
                await self._sse(response, chunk(i, {"role": "assistant", "content": ""}, None))
            finals: dict[int, RequestOutput] = {}
            parsers = {i: ToolCallStream() for i in range(n)} if tools else {}
            try:
                async for index, out in self._fan_in(jobs, base_id):
                    text = out.new_text
                    if index in parsers:
                        text = parsers[index].feed(text)
                    if text:
                        await self._sse(response, chunk(index, {"content": text}, None))
                    if not out.finished:
                        continue
                    finals[index] = out
                    finish = out.finish_reason
                    if index in parsers:
                        rest, calls = parsers[index].finish()
                        if rest:
                            await self._sse(response, chunk(index, {"content": rest}, None))
                        if calls:
                            deltas = [c.to_openai(k) for k, c in enumerate(calls)]
                            await self._sse(response, chunk(index, {"tool_calls": deltas}, None))
                            finish = _tool_finish(finish)
                    await self._sse(response, chunk(index, {}, finish))
            except (ValueError, RuntimeError) as exc:
                await self._sse(response, {"error": {"message": str(exc), "type": "server_error"}})
                return response
            if (body.get("stream_options") or {}).get("include_usage"):
                usage = self._usage([len(ids)], list(finals.values()), finals[0].num_cached_tokens)
                await self._sse(
                    response,
                    {
                        "id": base_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.model_name,
                        "choices": [],
                        "usage": usage,
                    },
                )
            await self._sse(response, "[DONE]")
            return response

        results: dict[int, RequestOutput] = {}
        try:
            async for index, out in self._fan_in(jobs, base_id):
                if out.finished:
                    results[index] = out
        except (ValueError, RuntimeError) as exc:
            return _error(500, str(exc), kind="server_error")
        choices = []
        for i in sorted(results):
            message: dict[str, Any] = {"role": "assistant", "content": results[i].text}
            finish = results[i].finish_reason
            if tools:
                content, calls = parse_tool_calls(results[i].text)
                if calls:
                    message = _assistant_message(content, calls)
                    finish = _tool_finish(finish)
            choices.append(
                {"index": i, "message": message, "logprobs": None, "finish_reason": finish}
            )
        return web.json_response(
            {
                "id": base_id,
                "object": "chat.completion",
                "created": created,
                "model": self.model_name,
                "choices": choices,
                "usage": self._usage(
                    [len(ids)], list(results.values()), results[0].num_cached_tokens
                ),
            }
        )


def _template_tool_call(call: Any) -> Any:
    """OpenAI sends arguments as JSON text; chat templates expect a mapping."""
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        return call
    args = call["function"].get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return call
    return {**call, "function": {**call["function"], "arguments": args}}


def _assistant_message(content: str, calls: list[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [c.to_openai() for c in calls],
    }


def _tool_finish(finish: str | None) -> str | None:
    # A call cut off by max_tokens still says "length"; a complete one ends the turn.
    return "tool_calls" if finish == "stop" else finish


def create_app(engine: LLMEngine, model_name: str) -> tuple[web.Application, AsyncEngine]:
    """Build the aiohttp app; the engine thread starts and stops with the app."""
    async_engine = AsyncEngine(engine)
    server = OpenAIServer(async_engine, model_name)

    async def on_startup(app: web.Application) -> None:
        async_engine.start()

    async def on_cleanup(app: web.Application) -> None:
        async_engine.shutdown()

    server.app.on_startup.append(on_startup)
    server.app.on_cleanup.append(on_cleanup)
    return server.app, async_engine


def serve(engine: LLMEngine, model_name: str, host: str = "127.0.0.1", port: int = 8000) -> None:
    app, _ = create_app(engine, model_name)
    web.run_app(app, host=host, port=port, handler_cancellation=True, print=None)

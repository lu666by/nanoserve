"""The engine loop: admit requests, schedule, run, sample, detokenize, stop."""

from __future__ import annotations

import itertools
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .block_manager import KVCacheManager
from .config import EngineConfig, parse_dtype
from .hub import resolve_model
from .model import CausalLM, load_model
from .request import Request
from .runner import ModelRunner
from .sampling import SamplingParams
from .scheduler import Scheduler
from .tokenizer import IncrementalDetokenizer, Tokenizer


@dataclass
class RequestOutput:
    """A request's progress after one step: what is new, and everything so far."""

    request_id: str
    prompt_token_ids: list[int]
    token_ids: list[int]
    text: str
    new_token_ids: list[int]
    new_text: str
    finished: bool
    finish_reason: str | None = None
    stop_reason: int | str | None = None
    num_cached_tokens: int = 0
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class EngineStats:
    steps: int = 0
    prompt_tokens: int = 0  # prompt tokens computed (cache hits excluded)
    generation_tokens: int = 0
    finished_requests: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0
    spec_steps: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.spec_accepted / self.spec_proposed if self.spec_proposed else 0.0


class LLMEngine:
    def __init__(
        self,
        model: CausalLM,
        config: EngineConfig | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        draft_model: CausalLM | None = None,
    ) -> None:
        self.config = config = config or EngineConfig()
        self.model = model
        self.model_config = mc = model.config
        self.tokenizer = tokenizer
        self.device = torch.device(config.device)
        num_blocks = config.resolve_num_blocks(mc)
        self.max_model_len = min(
            config.max_model_len or mc.max_position_embeddings, num_blocks * config.block_size
        )
        num_spec = config.num_speculative_tokens if draft_model is not None else 0
        self.kv = KVCacheManager(num_blocks, config.block_size, config.enable_prefix_caching)
        self.scheduler = Scheduler(
            self.kv,
            max_num_seqs=config.max_num_seqs,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_model_len=self.max_model_len,
            num_spec_tokens=num_spec,
        )
        self.runner = ModelRunner(
            model,
            self.kv,
            kv_dtype=parse_dtype(config.dtype),
            device=self.device,
            draft=draft_model,
        )
        self.speculative = draft_model is not None
        self.requests: dict[str, Request] = {}
        self.detokenizers: dict[str, IncrementalDetokenizer] = {}
        self.stats = EngineStats()
        self._seeds = random.Random(config.seed)
        self._ids = itertools.count()

    @classmethod
    def from_pretrained(cls, path: str | Path, config: EngineConfig | None = None) -> LLMEngine:
        """Load a checkpoint directory or a Hugging Face Hub repo id (downloaded once)."""
        config = config or EngineConfig()
        path = resolve_model(path)
        dtype = parse_dtype(config.dtype)
        model = load_model(path, dtype, config.device)
        tokenizer = Tokenizer.from_pretrained(path) if (path / "tokenizer.json").exists() else None
        draft = (
            load_model(resolve_model(config.draft_model), dtype, config.device)
            if config.draft_model
            else None
        )
        return cls(model, config, tokenizer=tokenizer, draft_model=draft)

    # -- requests ---------------------------------------------------------

    def add_request(
        self,
        prompt: str | Sequence[int],
        params: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> str:
        params = params or SamplingParams()
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("this engine has no tokenizer: pass token ids")
            token_ids = self.tokenizer.encode(prompt)
        else:
            token_ids = [int(t) for t in prompt]
        if not token_ids:
            raise ValueError("the prompt is empty")
        if len(token_ids) >= self.max_model_len:
            raise ValueError(
                f"prompt has {len(token_ids)} tokens; the limit is {self.max_model_len - 1}"
            )
        if max(token_ids) >= self.model_config.vocab_size or min(token_ids) < 0:
            raise ValueError("prompt contains token ids outside the vocabulary")
        request_id = request_id if request_id is not None else f"req-{next(self._ids)}"
        if request_id in self.requests:
            raise ValueError(f"duplicate request id {request_id!r}")
        generator = torch.Generator()
        generator.manual_seed(
            params.seed if params.seed is not None else self._seeds.getrandbits(63)
        )
        eos = set(self.model_config.eos_token_ids)
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            eos.add(self.tokenizer.eos_token_id)
        req = Request(request_id, token_ids, params, generator, frozenset(eos))
        self.requests[request_id] = req
        if self.tokenizer is not None:
            self.detokenizers[request_id] = IncrementalDetokenizer(
                self.tokenizer, token_ids, params
            )
        self.scheduler.add(req)
        return request_id

    def abort_request(self, request_id: str) -> None:
        req = self.requests.pop(request_id, None)
        if req is None:
            return
        self.scheduler.remove(req)
        self.detokenizers.pop(request_id, None)
        req.finish("abort")

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    # -- the loop ---------------------------------------------------------

    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        if not sched.scheduled:
            if self.scheduler.waiting and not self.scheduler.running:
                raise RuntimeError("cannot schedule any request: the KV cache is too small")
            return []
        results = self.runner.execute(sched)
        self.stats.steps += 1
        outputs = []
        for s in sched.scheduled:
            req = s.request
            result = results[req.request_id]
            n = req.num_tokens
            if s.num_spec_tokens:
                assert result.num_accepted is not None
                m = result.num_accepted
                req.num_computed_tokens = n + m
                req.draft_num_computed = min(n + m, n + s.num_spec_tokens - 1)
                req.spec_proposed += s.num_spec_tokens
                req.spec_accepted += m
                self.stats.spec_proposed += s.num_spec_tokens
                self.stats.spec_accepted += m
                self.stats.spec_steps += 1
            else:
                if n - req.num_computed_tokens > 1:  # a prompt chunk (or a recompute)
                    self.stats.prompt_tokens += s.num_new_tokens
                req.num_computed_tokens += s.num_new_tokens
                req.draft_num_computed = req.num_computed_tokens
            new_tokens = self._append(req, result.tokens)
            valid = (
                min(req.num_computed_tokens, req.draft_num_computed)
                if self.speculative
                else req.num_computed_tokens
            )
            self.kv.cache_blocks(req, valid)
            if req.finished:
                self.scheduler.remove(req)
                self.requests.pop(req.request_id, None)
                self.stats.finished_requests += 1
            if new_tokens or req.finished:
                outputs.append(self._output(req, new_tokens))
        return outputs

    def _append(self, req: Request, tokens: Sequence[int]) -> list[int]:
        """Append sampled tokens one by one, stopping at the first stop condition."""
        params = req.params
        detok = self.detokenizers.get(req.request_id)
        added = []
        for token in tokens:
            req.append_token(token)
            added.append(token)
            self.stats.generation_tokens += 1
            if token in params.stop_token_ids or (
                not params.ignore_eos and token in req.eos_token_ids
            ):
                req.finish("stop", token)
                break
            if detok is not None and (stop := detok.push(token)) is not None:
                req.finish("stop", stop)
                break
            if req.num_output_tokens >= params.max_tokens or req.num_tokens >= self.max_model_len:
                req.finish("length")
                break
        return added

    def _output(self, req: Request, new_tokens: list[int]) -> RequestOutput:
        detok = self.detokenizers.get(req.request_id)
        new_text = detok.take(req.finished) if detok else ""
        text = detok.text if detok else ""
        if req.finished:
            self.detokenizers.pop(req.request_id, None)
        metrics = {"arrival_time": req.arrival_time}
        if req.first_token_time is not None:
            metrics["first_token_time"] = req.first_token_time
        if req.finish_time is not None:
            metrics["finish_time"] = req.finish_time
        return RequestOutput(
            request_id=req.request_id,
            prompt_token_ids=req.prompt_token_ids,
            token_ids=list(req.output_token_ids),
            text=text,
            new_token_ids=new_tokens,
            new_text=new_text,
            finished=req.finished,
            finish_reason=req.finish_reason,
            stop_reason=req.stop_reason,
            num_cached_tokens=max(req.num_cached_tokens, 0),
            metrics=metrics,
        )

    def snapshot(self) -> dict[str, Any]:
        """Numbers for /metrics and benchmarks."""
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "kv_cache_usage": self.kv.usage,
            "num_blocks": self.kv.num_blocks,
            "prefix_cache_queries": self.kv.stats.queries,
            "prefix_cache_hits": self.kv.stats.hits,
            "preemptions": self.scheduler.num_preemptions,
            "steps": self.stats.steps,
            "prompt_tokens": self.stats.prompt_tokens,
            "generation_tokens": self.stats.generation_tokens,
            "spec_proposed": self.stats.spec_proposed,
            "spec_accepted": self.stats.spec_accepted,
            "time": time.time(),
        }


class LLM:
    """Offline batch generation: hand over all prompts, get all completions back."""

    def __init__(
        self,
        model: str | Path | CausalLM,
        config: EngineConfig | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        draft_model: CausalLM | None = None,
        **kwargs: Any,
    ) -> None:
        config = config or EngineConfig(**kwargs)
        if isinstance(model, (str, Path)):
            self.engine = LLMEngine.from_pretrained(model, config)
        else:
            self.engine = LLMEngine(model, config, tokenizer=tokenizer, draft_model=draft_model)

    def generate(
        self,
        prompts: str | Sequence[str] | Sequence[Sequence[int]],
        params: SamplingParams | Sequence[SamplingParams] | None = None,
    ) -> list[RequestOutput]:
        batch: list[Any] = (
            [prompts]
            if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int))
            else list(prompts)
        )
        if params is None or isinstance(params, SamplingParams):
            params = [params or SamplingParams()] * len(batch)
        if len(params) != len(batch):
            raise ValueError("need one SamplingParams per prompt")
        ids = [self.engine.add_request(p, sp) for p, sp in zip(batch, params, strict=True)]
        final: dict[str, RequestOutput] = {}
        while self.engine.has_unfinished_requests():
            for out in self.engine.step():
                if out.finished:
                    final[out.request_id] = out
        return [final[i] for i in ids]

    def chat(
        self,
        conversations: Sequence[dict[str, Any]] | Sequence[Sequence[dict[str, Any]]],
        params: SamplingParams | Sequence[SamplingParams] | None = None,
    ) -> list[RequestOutput]:
        tokenizer = self.engine.tokenizer
        if tokenizer is None:
            raise ValueError("chat needs a tokenizer")
        batch: list[Any] = (
            [conversations]
            if conversations and isinstance(conversations[0], dict)
            else list(conversations)
        )
        return self.generate([tokenizer.encode_chat(c) for c in batch], params)

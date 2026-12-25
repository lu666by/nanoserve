"""Command line: ``nanoserve serve``, ``generate``, ``demo`` and ``trace``."""

from __future__ import annotations

import argparse
import io
import re
import sys
import time
from pathlib import Path
from typing import Any

from .config import EngineConfig
from .demo import SETTINGS
from .demo import run as run_demo
from .engine import LLMEngine
from .hub import is_repo_id, resolve_model
from .sampling import SamplingParams
from .trace import load_trace, save_trace, trace_path

_UNITS = {"": 1, "k": 1e3, "m": 1e6, "g": 1e9, "ki": 2**10, "mi": 2**20, "gi": 2**30}


def parse_bytes(text: str) -> int:
    """``"512MiB"``, ``"2GB"``, ``"1e9"`` -> bytes."""
    match = re.fullmatch(r"\s*([0-9.eE+]+)\s*([kKmMgG]i?)?[bB]?\s*", text)
    if not match:
        raise argparse.ArgumentTypeError(f"not a size: {text!r}")
    number, unit = match.groups()
    return int(float(number) * _UNITS[(unit or "").lower()])


def _scheduler_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--block-size", type=int, default=16, help="tokens per KV cache block")
    p.add_argument(
        "--num-blocks", type=int, default=None, help="KV cache blocks (overrides memory)"
    )
    p.add_argument("--max-num-seqs", type=int, default=64, help="requests in the running batch")
    p.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=1024,
        help="tokens computed per step (prefill chunks + decodes)",
    )
    p.add_argument("--no-prefix-caching", action="store_true", help="disable prefix caching")
    p.add_argument("--num-speculative-tokens", type=int, default=4, help="draft tokens per step")


def _scheduler_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "block_size": args.block_size,
        "num_blocks": args.num_blocks,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_prefix_caching": not args.no_prefix_caching,
        "num_speculative_tokens": args.num_speculative_tokens,
    }


def _engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "model",
        help="a checkpoint directory (config.json + *.safetensors) or a Hugging Face Hub "
        "repo id such as Qwen/Qwen2.5-0.5B-Instruct (downloaded once, then cached)",
    )
    p.add_argument("--revision", default=None, help="branch, tag or commit of a Hub repo")
    p.add_argument("--device", default="cpu", help="cpu, cuda, cuda:1, mps ... (default: cpu)")
    p.add_argument(
        "--dtype",
        default=None,
        help="float32 | float16 | bfloat16 (default: float32 on CPU, bfloat16 elsewhere)",
    )
    p.add_argument(
        "--kv-cache-memory",
        type=parse_bytes,
        default=parse_bytes("1GiB"),
        help="memory for the KV cache, e.g. 512MiB, 4GiB (default: 1GiB)",
    )
    _scheduler_args(p)
    p.add_argument("--max-model-len", type=int, default=None, help="context length limit")
    p.add_argument("--draft-model", default=None, help="a smaller model for speculative decoding")
    p.add_argument("--draft-revision", default=None, help="branch, tag or commit of the draft repo")
    p.add_argument("--seed", type=int, default=0)


def _config(args: argparse.Namespace) -> EngineConfig:
    dtype = args.dtype or ("float32" if args.device == "cpu" else "bfloat16")
    return EngineConfig(
        **_scheduler_config(args),
        kv_cache_memory=args.kv_cache_memory,
        max_model_len=args.max_model_len,
        device=args.device,
        dtype=dtype,
        seed=args.seed,
        revision=args.revision,
        draft_model=args.draft_model,
        draft_revision=args.draft_revision,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nanoserve", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start an OpenAI-compatible server")
    _engine_args(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default=None, help="model id clients must use")
    serve.add_argument(
        "--trace",
        action="store_true",
        help="record what every step does; /trace is a page that replays the latest ones",
    )

    gen = sub.add_parser("generate", help="generate text for one prompt and print it")
    _engine_args(gen)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    gen.add_argument("--max-tokens", type=int, default=128)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--top-p", type=float, default=1.0)
    gen.add_argument("--top-k", type=int, default=-1)
    gen.add_argument(
        "--trace",
        metavar="FILE",
        help="record what every step does: *.html is a page that replays the run, *.json the data",
    )

    demo = sub.add_parser(
        "demo",
        help="watch the engine at work, without a model",
        description="Serves a dozen requests with a tiny random model and saves a page that replays"
        " the run step by step. Change a setting to see what it does.",
    )
    _scheduler_args(demo)
    demo.set_defaults(**SETTINGS)
    demo.add_argument("-o", "--output", default="nanoserve-demo.html", metavar="FILE")

    page = sub.add_parser("trace", help="turn a saved recording into the page that replays it")
    page.add_argument("recording", metavar="FILE.json")
    page.add_argument("-o", "--output", metavar="FILE.html", help="default: next to the recording")

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # Redirected output on Windows uses the system code page, which has no emoji.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
    try:
        {"serve": _serve, "generate": _generate, "demo": _demo, "trace": _page}[args.command](args)
        return 0
    except (FileNotFoundError, NotImplementedError, ValueError) as exc:
        parser.error(str(exc))  # a wrong path, an unsupported checkpoint, an impossible setting


def _say(text: str) -> None:
    print(f"[nanoserve] {text}", file=sys.stderr)


def _load(args: argparse.Namespace) -> tuple[LLMEngine, str]:
    """The engine, and what to call its model."""
    config = _config(args)
    started = time.perf_counter()
    path = resolve_model(args.model, args.revision)
    engine = LLMEngine.from_pretrained(path, config)
    loaded = time.perf_counter() - started
    mc = engine.model_config
    _say(
        f"{mc.model_type} {mc.num_layers}L/{mc.hidden_size}d loaded in {loaded:.1f}s; "
        f"{engine.kv.num_blocks} KV blocks x {config.block_size} tokens; "
        f"max_model_len={engine.max_model_len}"
        + (f"; speculating {config.num_speculative_tokens} tokens" if engine.speculative else "")
    )
    local = Path(args.model).expanduser().is_dir()
    return engine, args.model if is_repo_id(args.model) and not local else path.resolve().name


def _serve(args: argparse.Namespace) -> None:
    from .server import serve

    engine, name = _load(args)
    name = args.served_model_name or name
    address = f"http://{args.host}:{args.port}"
    _say(f"serving {name!r} on {address}/v1")
    if args.trace:
        engine.record(title=name)
        _say(f"recording every step; {address}/trace replays the latest ones")
    serve(engine, name, args.host, args.port)


def _generate(args: argparse.Namespace) -> None:
    trace = trace_path(args.trace) if args.trace else None
    engine, name = _load(args)
    if engine.tokenizer is None:
        raise FileNotFoundError("this checkpoint has no tokenizer.json")
    tokenizer = engine.tokenizer
    prompt = (
        tokenizer.encode_chat([{"role": "user", "content": args.prompt}])
        if args.chat
        else tokenizer.encode(args.prompt)
    )
    params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
    )
    recorder = engine.record(title=name) if trace else None
    engine.add_request(prompt, params)
    started = time.perf_counter()
    first = None
    count = 0
    try:
        while engine.has_unfinished_requests():
            for out in engine.step():
                if first is None and out.new_token_ids:
                    first = time.perf_counter() - started
                count = len(out.token_ids)
                print(out.new_text, end="", flush=True)
        elapsed = time.perf_counter() - started
    finally:  # a run that was interrupted can be looked at too
        print(flush=True)
        if recorder and trace:
            _say(f"saved {recorder.save(trace)}")
    rate = (count - 1) / (elapsed - first) if first is not None and count > 1 else 0.0
    extra = ""
    if engine.speculative and engine.stats.spec_proposed:
        extra = f", draft acceptance {engine.stats.acceptance_rate:.0%}"
    _say(
        f"{count} tokens; first token {1000 * (first or 0):.0f} ms; "
        f"{rate:.1f} tokens/s after that{extra}"
    )


def _demo(args: argparse.Namespace) -> None:
    output = trace_path(args.output)
    _say("a tiny model with random weights: no text worth reading, but the scheduling is real")
    engine = run_demo(EngineConfig(**_scheduler_config(args)))
    assert engine.recorder is not None
    trace, stats = engine.recorder.snapshot(), engine.stats
    prompt, cached = (sum(r[key] for r in trace["requests"]) for key in ("prompt", "cached"))
    facts = [
        f"{stats.finished_requests} requests in {stats.steps} steps",
        f"{stats.generation_tokens} output tokens",
        f"{cached:,} of {prompt:,} prompt tokens from the prefix cache",
        f"{engine.scheduler.num_preemptions} preemptions",
    ]
    if stats.spec_proposed:
        facts.append(f"{stats.spec_accepted} of {stats.spec_proposed} draft tokens accepted")
    _say(", ".join(facts))
    hint = ": open it in a browser" if output.suffix.lower() == ".html" else ""
    _say(f"saved {save_trace(trace, output)}{hint}")


def _page(args: argparse.Namespace) -> None:
    recording = Path(args.recording)
    output = trace_path(args.output or recording.with_suffix(".html"))
    _say(f"saved {save_trace(load_trace(recording), output)}")


if __name__ == "__main__":
    raise SystemExit(main())

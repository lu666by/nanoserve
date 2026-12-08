"""Command line: ``nanoserve serve`` and ``nanoserve generate``."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from .config import EngineConfig

_UNITS = {"": 1, "k": 1e3, "m": 1e6, "g": 1e9, "ki": 2**10, "mi": 2**20, "gi": 2**30}


def parse_bytes(text: str) -> int:
    """``"512MiB"``, ``"2GB"``, ``"1e9"`` -> bytes."""
    match = re.fullmatch(r"\s*([0-9.eE+]+)\s*([kKmMgG]i?)?[bB]?\s*", text)
    if not match:
        raise argparse.ArgumentTypeError(f"not a size: {text!r}")
    number, unit = match.groups()
    return int(float(number) * _UNITS[(unit or "").lower()])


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
    p.add_argument("--block-size", type=int, default=16, help="tokens per KV cache block")
    p.add_argument(
        "--num-blocks", type=int, default=None, help="KV cache blocks (overrides memory)"
    )
    p.add_argument(
        "--kv-cache-memory",
        type=parse_bytes,
        default=parse_bytes("1GiB"),
        help="memory for the KV cache, e.g. 512MiB, 4GiB (default: 1GiB)",
    )
    p.add_argument("--max-num-seqs", type=int, default=64, help="requests in the running batch")
    p.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=1024,
        help="tokens computed per step (prefill chunks + decodes)",
    )
    p.add_argument("--max-model-len", type=int, default=None, help="context length limit")
    p.add_argument("--no-prefix-caching", action="store_true", help="disable prefix caching")
    p.add_argument("--draft-model", default=None, help="a smaller model for speculative decoding")
    p.add_argument("--num-speculative-tokens", type=int, default=4, help="draft tokens per step")
    p.add_argument("--seed", type=int, default=0)


def _config(args: argparse.Namespace) -> EngineConfig:
    dtype = args.dtype or ("float32" if args.device == "cpu" else "bfloat16")
    return EngineConfig(
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        kv_cache_memory=args.kv_cache_memory,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_model_len,
        enable_prefix_caching=not args.no_prefix_caching,
        device=args.device,
        dtype=dtype,
        seed=args.seed,
        draft_model=args.draft_model,
        num_speculative_tokens=args.num_speculative_tokens,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nanoserve", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start an OpenAI-compatible server")
    _engine_args(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default=None, help="model id clients must use")

    gen = sub.add_parser("generate", help="generate text for one prompt and print it")
    _engine_args(gen)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    gen.add_argument("--max-tokens", type=int, default=128)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--top-p", type=float, default=1.0)
    gen.add_argument("--top-k", type=int, default=-1)

    args = parser.parse_args(argv)
    from .engine import LLMEngine
    from .hub import is_repo_id, resolve_model
    from .sampling import SamplingParams

    config = _config(args)
    started = time.perf_counter()
    try:
        path = resolve_model(args.model, args.revision)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    engine = LLMEngine.from_pretrained(path, config)
    loaded = time.perf_counter() - started
    mc = engine.model_config
    print(
        f"[nanoserve] {mc.model_type} {mc.num_layers}L/{mc.hidden_size}d loaded in {loaded:.1f}s; "
        f"{engine.kv.num_blocks} KV blocks x {config.block_size} tokens; "
        f"max_model_len={engine.max_model_len}"
        + (f"; speculating {config.num_speculative_tokens} tokens" if engine.speculative else ""),
        file=sys.stderr,
    )

    if args.command == "serve":
        from .server import serve as run_server

        local = Path(args.model).expanduser().is_dir()
        name = args.served_model_name or (
            args.model if is_repo_id(args.model) and not local else path.resolve().name
        )
        print(f"[nanoserve] serving {name!r} on http://{args.host}:{args.port}/v1", file=sys.stderr)
        run_server(engine, name, args.host, args.port)
        return 0

    if engine.tokenizer is None:
        parser.error("this checkpoint has no tokenizer.json")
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
    engine.add_request(prompt, params)
    started = time.perf_counter()
    first = None
    count = 0
    while engine.has_unfinished_requests():
        for out in engine.step():
            if first is None and out.new_token_ids:
                first = time.perf_counter() - started
            count = len(out.token_ids)
            print(out.new_text, end="", flush=True)
    elapsed = time.perf_counter() - started
    print()
    rate = (count - 1) / (elapsed - first) if first is not None and count > 1 else 0.0
    extra = ""
    if engine.speculative and engine.stats.spec_proposed:
        extra = f", draft acceptance {engine.stats.acceptance_rate:.0%}"
    print(
        f"[nanoserve] {count} tokens; first token {1000 * (first or 0):.0f} ms; "
        f"{rate:.1f} tokens/s after that{extra}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

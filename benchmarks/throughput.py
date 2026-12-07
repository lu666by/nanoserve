"""Offline throughput: nanoserve's continuous batching vs. Hugging Face ``generate``.

Every system serves the same requests and generates exactly the same number
of tokens per request (``ignore_eos``; random weights would stop at random
places otherwise), so "useful tokens per second" is comparable across rows.

* ``hf-sequential``: one request at a time, the way a naive server works.
* ``hf-static-batch``: fixed batches of B requests with left padding; each
  batch runs until its *longest* request is done, so short requests idle.
* ``nanoserve``: continuous batching with a paged KV cache.

The weights are random: the model has the shape of a real checkpoint, which
is all that matters for speed, and nothing has to be downloaded.

    python benchmarks/throughput.py --preset smollm2-135m --requests 64
    python benchmarks/throughput.py --preset qwen2.5-0.5b --device cuda --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import tempfile
import time
from pathlib import Path

import torch

PRESETS = {
    # architecture shapes of public checkpoints
    "smollm2-135m": dict(
        arch="llama",
        vocab_size=49152,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        tie_word_embeddings=True,
        rope_theta=100000.0,
    ),
    "qwen2.5-0.5b": dict(
        arch="qwen2",
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    ),
}


def make_checkpoint(preset: str, path: Path, dtype: torch.dtype):
    import transformers

    spec = dict(PRESETS[preset])
    arch = spec.pop("arch")
    cls, cfg_cls = {
        "llama": (transformers.LlamaForCausalLM, transformers.LlamaConfig),
        "qwen2": (transformers.Qwen2ForCausalLM, transformers.Qwen2Config),
    }[arch]
    torch.manual_seed(0)
    config = cfg_cls(**spec, max_position_embeddings=4096)
    config.eos_token_id = None
    model = cls(config).to(dtype).eval()
    model.generation_config.eos_token_id = None
    model.save_pretrained(path)
    return model


def workload(n: int, seed: int, prompt_range, output_range, vocab: int):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        p = rng.randint(*prompt_range)
        o = rng.randint(*output_range)
        reqs.append(([rng.randrange(10, vocab) for _ in range(p)], o))
    return reqs


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def run_hf_sequential(model, reqs, device):
    sync(device)
    start = time.perf_counter()
    for prompt, out_len in reqs:
        ids = torch.tensor([prompt], device=device)
        model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=out_len,
            pad_token_id=0,
        )
    sync(device)
    return time.perf_counter() - start


@torch.inference_mode()
def run_hf_static(model, reqs, device, batch_size):
    sync(device)
    start = time.perf_counter()
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i : i + batch_size]
        width = max(len(p) for p, _ in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, (prompt, _) in enumerate(batch):  # left padding
            ids[row, width - len(prompt) :] = torch.tensor(prompt)
            mask[row, width - len(prompt) :] = 1
        model.generate(
            ids.to(device),
            attention_mask=mask.to(device),
            do_sample=False,
            max_new_tokens=max(o for _, o in batch),
            pad_token_id=0,
        )
    sync(device)
    return time.perf_counter() - start


def run_nanoserve(path, reqs, device, dtype, block_size, budget, max_seqs):
    from nanoserve import LLM, EngineConfig, SamplingParams

    llm = LLM(
        path,
        EngineConfig(
            device=device,
            dtype=dtype,
            block_size=block_size,
            kv_cache_memory=2 << 30,
            max_num_batched_tokens=budget,
            max_num_seqs=max_seqs,
        ),
    )
    params = [SamplingParams(max_tokens=o, temperature=0, ignore_eos=True) for _, o in reqs]
    llm.generate([reqs[0][0]], params[:1])  # warm-up
    sync(device)
    start = time.perf_counter()
    outs = llm.generate([p for p, _ in reqs], params)
    sync(device)
    elapsed = time.perf_counter() - start
    assert [len(o.token_ids) for o in outs] == [o for _, o in reqs]
    return elapsed, llm.engine.stats.steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="smollm2-135m")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, nargs=2, default=(32, 512))
    ap.add_argument("--output-len", type=int, nargs=2, default=(16, 256))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--static-batch", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--skip", nargs="*", default=[], help="systems to skip")
    ap.add_argument("--json", type=Path, default=None, help="write results here")
    args = ap.parse_args()

    from nanoserve.config import parse_dtype

    dtype = parse_dtype(args.dtype)
    vocab = PRESETS[args.preset]["vocab_size"]
    reqs = workload(args.requests, 0, args.prompt_len, args.output_len, vocab)
    useful = sum(o for _, o in reqs)
    print(
        f"# {args.requests} requests, prompts {args.prompt_len}, outputs {args.output_len}; "
        f"{useful} output tokens; {args.preset} on {args.device} ({args.dtype}); "
        f"torch {torch.__version__}, {torch.get_num_threads()} threads, "
        f"{platform.processor() or platform.machine()}"
    )
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        hf = make_checkpoint(args.preset, Path(tmp), dtype).to(args.device)
        if "nanoserve" not in args.skip:
            secs, steps = run_nanoserve(
                tmp,
                reqs,
                args.device,
                args.dtype,
                args.block_size,
                args.max_num_batched_tokens,
                args.max_num_seqs,
            )
            results["nanoserve"] = secs
            print(f"nanoserve        {secs:8.1f} s  {useful / secs:8.1f} tok/s  ({steps} steps)")
        if "hf-static-batch" not in args.skip:
            secs = run_hf_static(hf, reqs, args.device, args.static_batch)
            results["hf-static-batch"] = secs
            print(
                f"hf-static-batch  {secs:8.1f} s  {useful / secs:8.1f} tok/s  "
                f"(B={args.static_batch})"
            )
        if "hf-sequential" not in args.skip:
            secs = run_hf_sequential(hf, reqs, args.device)
            results["hf-sequential"] = secs
            print(f"hf-sequential    {secs:8.1f} s  {useful / secs:8.1f} tok/s")
    if args.json:
        args.json.write_text(
            json.dumps(
                {"args": vars(args) | {"json": None}, "useful_tokens": useful, "seconds": results},
                indent=2,
                default=str,
            )
        )


if __name__ == "__main__":
    main()

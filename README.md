# nanoserve

[![CI](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/nanoserve)](https://pypi.org/project/nanoserve/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**English** | [简体中文](README.zh-CN.md)

A small, readable LLM inference engine with the techniques that make vLLM
fast — **PagedAttention, automatic prefix caching, continuous batching with
chunked prefill, speculative decoding** — and an **OpenAI-compatible
streaming server**, in about 1,500 lines of plain PyTorch for the engine
itself. It runs Llama, Qwen2 and Qwen3 checkpoints on a laptop CPU (or any
device PyTorch supports), and it is tested **token for token against Hugging
Face `transformers`**.

```bash
nanoserve serve Qwen/Qwen2.5-0.5B-Instruct --port 8000   # downloaded once, then cached
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "Explain paged attention in one sentence."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Why another one?

Production engines are the wrong place to *learn* how serving works: vLLM and
SGLang are hundreds of thousands of lines with custom CUDA kernels. The
minimal re-implementations are GPU-only (they need FlashAttention or Triton).
nanoserve sits in between:

* **every idea is a few hundred lines**, in the order a request meets them —
  [the design notes](docs/design.md) walk through the code;
* **it runs anywhere PyTorch runs**, including a CPU-only laptop or a CI
  runner, so you can step through a scheduler decision in a debugger;
* **it is differential-tested**: the same random weights go through nanoserve
  and `transformers`, and logits must agree to float rounding — for every
  architecture, for prompts split into uneven chunks, and for batches that mix
  prefills with decodes. A CI job does the same with real checkpoints.

## What's inside

| | where | what it does |
|---|---|---|
| Paged KV cache | [`attention.py`](src/nanoserve/attention.py) | K/V live in fixed-size blocks; a block table maps positions to blocks. No per-request reservation, no fragmentation. One flat token batch per step; GQA without copying keys. |
| Model | [`model.py`](src/nanoserve/model.py) | Llama / Qwen2 / Qwen3 (RoPE incl. Llama 3 scaling, Qwen3 q/k-norm, biases, tied embeddings), loads `*.safetensors` directly. |
| Prefix caching | [`block_manager.py`](src/nanoserve/block_manager.py) | Full blocks are named by a chained BLAKE2b hash of the whole prefix. Freed blocks stay findable until evicted (LRU, tail first). A shared system prompt is computed once. |
| Continuous batching | [`scheduler.py`](src/nanoserve/scheduler.py) | A token budget per step, running requests first. Long prompts are chunked so they never stall streaming requests. Out of memory → preempt the youngest request and recompute it later (mostly from the prefix cache). |
| Speculative decoding | [`runner.py`](src/nanoserve/runner.py), [`sampling.py`](src/nanoserve/sampling.py) | A draft model proposes k tokens, the target verifies them in one pass, rejection sampling keeps the output distribution *exactly* the target's. The draft shares the target's block tables. |
| Sampling | [`sampling.py`](src/nanoserve/sampling.py) | temperature, top-k, top-p, min-p; a private seeded generator per request, so results don't depend on what else is in the batch. |
| Text | [`tokenizer.py`](src/nanoserve/tokenizer.py) | `tokenizer.json` via Rust `tokenizers`, chat templates via Jinja (no `transformers` needed at runtime), streaming detokenization that never emits half a character or half a stop string. |
| Server | [`server.py`](src/nanoserve/server.py) | `/v1/completions`, `/v1/chat/completions` (SSE streaming, `n`, `stop`, `seed`, usage incl. cached tokens), `/v1/models`, `/metrics` (Prometheus), aborts on client disconnect. |
| Tool calling | [`tools.py`](src/nanoserve/tools.py) | `tools` go into the chat template; Hermes-style `<tool_call>` blocks (Qwen2.5, Qwen3, SmolLM2, Hermes) come back as OpenAI `tool_calls`, streamed too — ordinary text is forwarded as it is generated, a call is held back until it is complete. |

## Install

```bash
pip install nanoserve
# CPU-only machines: install the small CPU build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Any Llama, Qwen2 or Qwen3 checkpoint works: a Hugging Face Hub repo id such as
`Qwen/Qwen2.5-0.5B-Instruct` (only `*.json`, `*.safetensors` and tokenizer files are
downloaded, into the usual Hugging Face cache; `--revision` pins a branch, tag or commit), or a
local directory with `config.json`, `*.safetensors` and `tokenizer.json`.

## Use it

**Server** — any OpenAI client works, see above.

```bash
nanoserve serve MODEL [--device cuda] [--kv-cache-memory 4GiB] \
    [--max-num-batched-tokens 1024] [--draft-model SMALL_MODEL --num-speculative-tokens 4]
```

**Tool calling** — the request's `tools` are rendered by the model's own chat template, and the
model's `<tool_call>` blocks come back as `tool_calls`, streamed or not:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
messages = [{"role": "user", "content": "What is the weather like in Paris right now?"}]
reply = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct", messages=messages, tools=tools, temperature=0
).choices[0]
call = reply.message.tool_calls[0]
print(reply.finish_reason, call.function.name, call.function.arguments)
messages += [
    reply.message,
    {"role": "tool", "tool_call_id": call.id, "content": '{"temperature_c": 22, "sky": "sunny"}'},
]
```

`tool_choice` may be `"auto"` or `"none"`; nanoserve cannot force a call, so `"required"` and
named functions are rejected with a 400 rather than silently ignored.

**One prompt from the command line**

```bash
nanoserve generate HuggingFaceTB/SmolLM2-360M-Instruct --chat \
    --prompt "Write a haiku about the ocean." --draft-model HuggingFaceTB/SmolLM2-135M-Instruct
```

**Python**

```python
from nanoserve import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=32)
outputs = llm.chat(
    [[{"role": "user", "content": f"Give me a fun fact about the number {i}."}] for i in range(32)],
    SamplingParams(max_tokens=64, temperature=0.7, seed=0),
)
print(outputs[0].text)
```

## How do you know it's right?

Serving bugs are rarely crashes; they are an off-by-one in a mask that makes
the model slightly worse. So the test suite (157 tests, about a minute on a laptop)
checks behaviour against an independent implementation wherever it can:

* **Logits match `transformers`** to ~1e-6 for Llama (Llama 3 RoPE scaling),
  Llama with biases and linear RoPE scaling, Qwen2 (tied embeddings) and Qwen3
  (q/k-norm, `head_dim ≠ hidden/heads`) — for whole prompts, for prompts fed
  in uneven chunks on top of a partly filled cache, and for one flat batch
  that mixes prefills, mid-prompt chunks and batched decodes, with
  deliberately scattered block tables.
* **Greedy outputs are identical to `transformers.generate`** while the
  engine is starved: 96 tokens of KV cache for six requests that need up to
  64 each and 16 tokens per step, so preemption, recomputation and chunked
  prefill all happen.
* **Prefix caching changes nothing** but speed: the same outputs with the
  cache on and off.
* **Speculative decoding is exact for greedy decoding** (identical to the
  target's output for k = 1, 3, 6, also under preemption and prefix caching)
  and **distribution-preserving for sampling**: a statistical test checks the
  rejection sampler against the target distribution, and a second test
  intercepts every `(p, q)` pair the engine hands to the sampler and
  recomputes both with `transformers`.
* **Seeded sampling doesn't depend on the batch**: the same seed gives the
  same tokens alone or among other requests.
* **The server is tested with the official `openai` client**: streaming vs.
  non-streaming, `n`, stop strings, usage, error responses, and that a client
  disconnect frees the request's KV blocks.
* **Real checkpoints in CI**: SmolLM2-135M/360M, Qwen2.5-0.5B and Qwen3-0.6B
  are downloaded and compared with `transformers` — tokenizer ids, rendered
  chat templates (with tool schemas too), logits, and 32-token greedy generations; and the
  models that support tools must answer a weather question with a call that parses.
* **Tool calls** are parsed by a streaming parser that is checked against parsing the whole text
  at random chunk boundaries, and the server's `tool_calls` (streamed and not) go through the
  official client.

## Benchmarks

Numbers from one laptop: a 12th-gen Intel Core CPU (PyTorch using 14
threads) and an RTX 3060 Laptop GPU, PyTorch 2.7.1. The benchmarks use random
weights with the exact shape of a public checkpoint — speed does not depend on
the values, and nothing has to be downloaded — and force every request to
generate exactly its token budget, so all systems do the same work.

**Offline throughput** ([`benchmarks/throughput.py`](benchmarks/throughput.py)):
prompts of 32–512 tokens, outputs of 16–256 tokens, drawn at random.

| setup | nanoserve | HF `generate`, static batches of 16 | HF `generate`, one request at a time |
|---|---:|---:|---:|
| CPU, SmolLM2-135M shape, fp32, 32 requests, 4,637 output tokens | **161.6 tok/s** (28.7 s) | 49.5 tok/s (93.8 s) | 20.4 tok/s (227.5 s) |
| GPU, Qwen2.5-0.5B shape, bf16, 64 requests, 7,471 output tokens | **1,039.6 tok/s** (7.2 s) | 337.4 tok/s (22.1 s) | 36.6 tok/s (204.2 s) |

A static batch runs until its longest request is done while the others idle;
continuous batching refills a finished request's slot at the next step, which
is worth about 3× here. On the CPU, the torch profiler puts about 43% of the
step time in the linear layers, 14% in attention (SDPA) and 13% in gathering
K/V blocks with `index_select`: the price of a reference PagedAttention
without a fused kernel.

**Prefix caching** ([`benchmarks/prefix_cache.py`](benchmarks/prefix_cache.py)):
10 requests one after another, each a 2,048-token shared prefix and a 32-token
question; CPU, SmolLM2-135M shape.

| | time to first token |
|---|---:|
| caching off | 3,155 ms (mean of 10) |
| caching on, first request | 2,975 ms |
| caching on, requests 2–10 | **137 ms** (mean), 23× faster than without caching |

**Speculative decoding** ([`benchmarks/spec_decode.py`](benchmarks/spec_decode.py))
needs a real target/draft pair, so it runs in
[CI](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml):
SmolLM2-360M-Instruct as the target, SmolLM2-135M-Instruct as the draft, 8
chat prompts, greedy, up to 96 tokens, one request at a time, fp32 on a
2-thread runner. The script also checks that the output is identical to plain
greedy decoding.

| draft tokens per step (k) | tokens/s | speed-up | accepted drafts | tokens per target pass |
|---:|---:|---:|---:|---:|
| – (no draft) | 12.3 | 1.00× | – | 1.00 |
| 2 | 8.8 | 0.72× | 73% | 2.45 |
| 4 | 9.5 | 0.77× | 57% | 3.26 |
| 6 | 8.8 | 0.72× | 48% | 3.81 |

The draft is accepted often, and each target pass yields up to 3.8 tokens, yet
the end result is slower. This pair is the wrong shape for speculation on a CPU:
the 135M draft has 30 layers to the target's 32, and for one sequence at a
time the per-layer overhead, not the arithmetic, sets the step time, so a
draft step costs almost as much as a target step. Speculation pays when a
draft step is much cheaper than a target step: a shallow draft, a much larger
target, or a memory-bound GPU.

## How it works

The [design notes](docs/design.md) go through the engine in the order a
request meets it, with the details that are easy to get wrong:

* why chunked prefill needs an *offset* causal mask (`is_causal=True` is wrong
  once there is a cache);
* why a prefix-cache lookup must leave at least one prompt token uncached;
* why a cached-but-unreferenced block counts against free memory on admission;
* why preemption must never pick an older request (guaranteed progress);
* how the draft model's cache stays valid without its own block tables;
* why streaming has to hold back `len(stop) − 1` characters.

## Limitations

nanoserve is for learning, experimenting and small deployments, not a vLLM
replacement:

* no custom kernels or CUDA graphs — attention gathers blocks with
  `index_select` (the "reference" PagedAttention), so on a GPU it is far from
  vLLM;
* no tensor/pipeline parallelism, quantization, LoRA, multimodal inputs;
* no logprobs, penalties or guided decoding (rejected with a 400); tool calls are parsed in the
  Hermes `<tool_call>` format only, so Llama 3.x's own JSON tool format is not recognised;
* Llama, Qwen2 and Qwen3 only; no sliding-window attention; RoPE scaling
  `default`, `linear` and `llama3` only.

## Prior art

[vLLM](https://github.com/vllm-project/vllm) (PagedAttention, Kwon et al.
SOSP '23), [SGLang](https://github.com/sgl-project/sglang) (RadixAttention),
Orca (iteration-level scheduling, OSDI '22), Sarathi-Serve (chunked prefill,
OSDI '24), [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) and
[gpt-fast](https://github.com/pytorch-labs/gpt-fast) (small, fast GPU
engines), speculative decoding by Leviathan et al. (ICML '23) and Chen et al.
(2023).

## License

MIT

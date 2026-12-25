# Benchmarks

All numbers come from one laptop unless it says otherwise: an Intel Core i7-12700H (PyTorch using 14
threads) and an RTX 3060 Laptop GPU, PyTorch 2.7.1. Throughput and prefix caching are measured with random
weights in the exact shape of a public checkpoint: speed does not depend on the values, and nothing has to
be downloaded. Every request generates exactly its token budget, so all systems do the same work.

The laptop was not equally fast every day. On 8 December 2026 it was idle and at full speed. On 25 December
it ran at about 1.9 GHz with other programs open, and the same work took between 1.1 and 3.2 times as long. So
compare numbers within a table, not between tables.

- [Throughput](#throughput)
- [Prefix caching](#prefix-caching)
- [The token budget: throughput against pauses](#the-token-budget-throughput-against-pauses)
- [Sampling](#sampling)
- [Speculative decoding](#speculative-decoding)
- [Recording](#recording)

## Throughput

[`benchmarks/throughput.py`](../benchmarks/throughput.py): prompts of 32 to 512 tokens, outputs of 16
to 256 tokens, drawn at random.

| Setup | nanoserve | `transformers`, static batches of 16 | `transformers`, one request at a time |
|---|---:|---:|---:|
| CPU, SmolLM2-135M shape, fp32, 32 requests, 4,637 output tokens | **161.6 tok/s** (28.7 s) | 49.5 tok/s (93.8 s) | 20.4 tok/s (227.5 s) |
| GPU, Qwen2.5-0.5B shape, bf16, 64 requests, 7,471 output tokens | **1,039.6 tok/s** (7.2 s) | 337.4 tok/s (22.1 s) | 36.6 tok/s (204.2 s) |

A static batch runs until its longest request is done while the others idle. Continuous batching
refills a finished request's slot at the next step, which is worth about 3× here. On the CPU, the
torch profiler puts about 43% of the step time in the linear layers, 14% in attention (SDPA) and 13%
in gathering K/V blocks with `index_select`: the price of a reference PagedAttention without a fused
kernel.

The table is from version 0.1.0 on 8 December. On the slower laptop of 25 December, version 0.3.0 reached
114 tok/s on the CPU, against 43 and 18, and 350 on the GPU, against 105 and 11 (the last one from 8 of the 64
requests). Run in turn on that day, versions 0.1.0, 0.2.0 and 0.3.0 did the work of either row in the same
number of steps and at the same speed.

## Prefix caching

[`benchmarks/prefix_cache.py`](../benchmarks/prefix_cache.py): 10 requests one after another, each a
2,048-token shared prefix and a 32-token question; CPU, SmolLM2-135M shape.

| Time to first token | 0.1.0, 8 December | 0.3.0, 25 December |
|---|---:|---:|
| Caching off (mean of 10) | 3,155 ms | 8,699 ms |
| Caching on, first request | 2,975 ms | 8,193 ms |
| Caching on, requests 2 to 10 (mean) | **137 ms** | **241 ms** |

The laptop is the difference between the columns, not the version: run in turn on 25 December, 0.1.0, 0.2.0 and
0.3.0 all needed 6.5 to 7 seconds for a prompt of this length.

## The token budget: throughput against pauses

A real server with a real model, SmolLM2-360M-Instruct on the CPU. Eight chats with the same system prompt
arrive within 2.5 seconds; two seconds later, while they are being answered, comes a document of 996 tokens. Three
runs with each budget, recorded with `--trace`; the numbers are those on the page.

| `--max-num-batched-tokens` | 1,024 (default) | 128 |
|---|---:|---:|
| Longest pause between two tokens | 2.40, 2.86 and 2.94 s | **0.45, 0.50 and 0.51 s** |
| First token of the answer about the document | 2.42, 2.92 and 3.03 s | 3.62, 3.66 and 3.91 s |
| Time for everything | 12.9, 14.4 and 15.0 s | 13.0, 13.6 and 14.3 s |

With the default, the whole document fits into one step, and nobody gets a token until that step is done. With
128, it is read in nine pieces, and each of these steps also gives the eight others a token.
[`benchmarks/long_prompt.py`](../benchmarks/long_prompt.py) sends these requests to a server of yours.

## Sampling

[`benchmarks/sampling.py`](../benchmarks/sampling.py): turning the logits of 16 requests into tokens,
with a vocabulary of 151,936 tokens and `temperature=0.8`. The textbook way (sort each row, then
`torch.multinomial`), which nanoserve used up to version 0.2.0, costs more than the model itself. Median of
three runs, the two versions in turn, on 25 December:

| ms per step | CPU | GPU |
|---|---:|---:|
| `top_p=0.9`, textbook | 734 | 149 |
| `top_p=0.9`, nanoserve 0.2.0 | 772 | 135 |
| `top_p=0.9`, nanoserve 0.3.0 | **19** | **5.3** |
| `top_k=50`, nanoserve 0.3.0 | 19 | 4.7 |
| temperature only, nanoserve 0.3.0 | 8.8 | 3.6 |

What that means for whole answers, with real models: 16 requests at once, 64 tokens each, `temperature=0.8` and
`top_p=0.9`, median of six runs per version:

| tok/s | nanoserve 0.2.0 | nanoserve 0.3.0 |
|---|---:|---:|
| SmolLM2-135M-Instruct, CPU, fp32 | 79 | **256** |
| SmolLM2-360M-Instruct, GPU, bf16 | 234 | **434** |

## Speculative decoding

[`benchmarks/spec_decode.py`](../benchmarks/spec_decode.py) needs a real pair of models, so it runs in
[CI](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml): SmolLM2-360M-Instruct as the
target, SmolLM2-135M-Instruct as the draft, 8 chat prompts, greedy, up to 96 tokens, one request at a
time, fp32 on a 2-thread runner. The script also checks that the output is identical to plain greedy
decoding.

| Draft tokens per step (k) | Tokens/s | Speed-up | Accepted drafts | Tokens per target pass |
|---:|---:|---:|---:|---:|
| none | 12.3 | 1.00× | – | 1.00 |
| 2 | 8.8 | 0.72× | 73% | 2.45 |
| 4 | 9.5 | 0.77× | 57% | 3.26 |
| 6 | 8.8 | 0.72× | 48% | 3.81 |

The draft is accepted often, and each target pass yields up to 3.8 tokens, yet the end result is
slower. This pair is the wrong shape for speculation on a CPU: the 135M draft has 30 layers to the
target's 32, and for one sequence at a time the overhead per layer, not the arithmetic, sets the step
time, so a draft step costs almost as much as a target step. Speculation pays when a draft step is
much cheaper than a target step: a shallow draft, a much larger target, or a GPU that is limited by
memory bandwidth.

## Recording

What `--trace` costs: the time spent in the recorder, next to the time of the steps themselves, on the CPU.

| | Requests in a step | A step | of which recording | Size of a step |
|---|---:|---:|---:|---:|
| SmolLM2-360M-Instruct | 20 | 245 ms | 0.09 ms (0.04%) | 0.3 kB |
| the tiny model of `nanoserve demo` | 7 | 5.6 ms | 0.07 ms (1.3%) | 0.1 kB |
| the same, many requests | 44 | 13.4 ms | 0.24 ms (1.8%) | 0.5 kB |

The latest 4,000 steps are kept, so a recording does not grow without end. With 32 requests in every step, the
page came to 2.2 MB and opened in about a second.

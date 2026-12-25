<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/banner-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/banner-light.png" width="846" alt="nanoserve: an LLM inference engine small enough to read, with every step on display">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/nanoserve/actions/workflows/ci.yml"><img src="https://github.com/lu666by/nanoserve/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/nanoserve/"><img src="https://img.shields.io/pypi/v/nanoserve" alt="PyPI"></a>
  <a href="https://pypi.org/project/nanoserve/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 to 3.13"></a>
  <a href="https://github.com/lu666by/nanoserve/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center"><b>English</b> · <a href="https://github.com/lu666by/nanoserve/blob/main/README.zh-CN.md">简体中文</a></p>

An LLM server makes thousands of decisions that you never see. It puts requests into a batch that is
already running, cuts long prompts into pieces, hands out memory in blocks, and takes it away again when it
runs out. From outside, all of that looks the same: an answer that was fast, or one that was not.

**nanoserve is an inference engine that shows you every one of these decisions, with the reason, and that is
small enough to read.** It has what makes vLLM fast (PagedAttention, prefix caching, continuous batching,
speculative decoding) in 1,440 lines of plain PyTorch. It serves Llama, Qwen2 and Qwen3 models
through an OpenAI-compatible API, on a laptop CPU or a GPU. In full precision (float32), greedy decoding gives
the same tokens as Hugging Face `transformers`.

```bash
pip install nanoserve
nanoserve demo          # no model, no GPU, nothing to download: writes the page below
```

You can also [**click through this page in your browser**](https://lu666by.github.io/nanoserve/), with a guided tour and nothing
to install.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/demo-dark.webp">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/demo-light.webp" width="846" alt="A recording that is being played. On the left, over 76 steps: the tokens computed in each step, a row for each of twelve requests, and the KV cache filling up. On the right, the current step in words, for example: report-1 needed KV blocks and there were not enough free ones, so chat-4, the last to join, was preempted.">
  </picture>
  <br>
  <sub>Twelve requests, a small KV cache and a draft model. The weights are random, so the answers mean nothing. Who
  waits, who shares a prefix and who is preempted is decided by the real engine.</sub>
</p>

## What it shows

**Why a request had to wait.** The scheduler notes its reason when it decides, and the page repeats it: the
token budget was used up, the batch was full, there were no free blocks, or somebody was preempted in that
step. Nothing is guessed afterwards.

**Where the memory went.** For every step you see which block of the KV cache belongs to one request, which
is shared by several, which is free but still holds a prefix, and which cached prefix was overwritten.

**What the tricks were worth.** How many prompt tokens came out of the prefix cache, how many draft tokens
were accepted, and how much was computed twice because of a preemption.

**Where the answers stopped.** The page finds the longest pause between two tokens, and one click opens the
step that caused it.

## See your own model at work

Start the server with `--trace`, send it your requests, and open `/trace`:

```bash
nanoserve serve HuggingFaceTB/SmolLM2-360M-Instruct --trace     # then: http://127.0.0.1:8000/trace
```

Here, eight people were getting answers from SmolLM2-360M, on a laptop CPU, when somebody sent a document of
996 tokens:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/real-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/real-light.png" width="846" alt="Two recordings of the same nine requests over 14 seconds. Left, 1,024 tokens per step, the default: one step computes the whole document and takes 2.9 seconds, and all eight answers stop for as long. Right, 128 tokens per step: the document is computed in nine small pieces, and the longest pause between two tokens is 0.5 seconds.">
  </picture>
</p>

On the left, the page reported a longest pause of 2.9 seconds. One click on it opens the step that caused it: the
whole document fitted into the token budget, so a single step computed all of it (orange), and eight answers (blue)
stood still until that step was done. On the right are the same requests after a restart with
`--max-num-batched-tokens 128`. The document is read in nine pieces, the others get a token with each of them, and no
answer stops for longer than half a second. The price is on the page too: the answer about the document begins after
3.9 seconds instead of 2.9. To try it on your server, run
[`benchmarks/long_prompt.py`](https://github.com/lu666by/nanoserve/blob/main/benchmarks/long_prompt.py).

A recording is a single HTML file that loads nothing from anywhere. It holds the name of the model, request ids
and numbers of tokens, but no prompts, no answers and no token ids, so you can attach it to a bug report.
Recording costs 0.1 to 0.2 ms per step, and only the latest 4,000 steps are kept, so a server can leave it on.
[More about recordings](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md#recording-a-run).

## Serve a model

```bash
nanoserve serve Qwen/Qwen2.5-0.5B-Instruct      # downloaded once, then cached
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

Llama, Qwen2 and Qwen3 checkpoints work, from the Hugging Face Hub or a local directory. Streaming, tool
calling, `n`, `stop`, `seed`, `chat_template_kwargs` and Prometheus metrics are there. So are a
[Python API and a command line](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md) for a single
prompt. Known options that nanoserve lacks, such as JSON mode or log-probabilities, are refused with a clear
error, not quietly ignored.

It is also handy when you need a real model behind a real API for testing other software, on a machine
without a GPU: the CI of [whichmodel](https://github.com/lu666by/whichmodel) and
[cachetap](https://github.com/lu666by/cachetap) runs against nanoserve.

On a machine without a GPU, install the CPU build of PyTorch first. It is much smaller:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Read the code

In the order in which a request meets it. The [design notes](https://github.com/lu666by/nanoserve/blob/main/docs/design.md)
walk through the same files and explain what is easy to get wrong.

| file | lines | what happens there |
|---|---:|---|
| [`scheduler.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/scheduler.py) | 142 | Continuous batching under a token budget, prompts in chunks, and who has to give way when memory runs out |
| [`block_manager.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/block_manager.py) | 161 | The KV cache in blocks with reference counts; a chained hash finds the blocks of a known prefix |
| [`attention.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/attention.py) | 117 | Attention over scattered blocks, for one flat batch of prompt chunks and single tokens |
| [`model.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/model.py) | 164 | Llama, Qwen2 and Qwen3 in one model definition; loads `*.safetensors` directly |
| [`runner.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/runner.py) | 179 | One step of the model, and speculative decoding with a second model that shares the block tables |
| [`sampling.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/sampling.py) | 110 | Temperature, top-k, top-p and min-p for a whole batch without sorting the vocabulary; rejection sampling |
| [`engine.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/engine.py) | 345 | The loop that ties it together, stop conditions, and what happens when a step fails |

The lines are code, without blank lines, comments and docstrings. Together with the settings and the request
state they are the 1,440 above. The tokenizer, the server, tool calling, the command line and the
recorder come on top.

It runs in a debugger on any laptop. Put a breakpoint into `Scheduler.schedule`, start `nanoserve demo`, and
you stop at every step of the picture above.

## Is it right?

Serving bugs are rarely crashes. They are an off-by-one in a mask that makes the model slightly worse. So the
300 tests compare with an independent implementation wherever there is one:

- The same weights give the same logits as `transformers`, for every architecture, for prompts cut into uneven
  chunks, and for batches that mix prompts with decoding.
- Greedy answers are identical to `transformers.generate`, also while requests are preempted and recomputed
  because the KV cache is far too small. That is in float32. In bfloat16, the default on a GPU, rounding depends
  on the batch: about half of the answers of up to 64 tokens differ somewhere, and as many do when `transformers`
  itself works in batches ([measured](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md#the-same-tokens)).
- Speculative decoding gives exactly the tokens of the large model, or, when sampling, its distribution.
- A replayed recording is compared with the engine's own state in every step of random runs.
- In CI, the same is checked with real SmolLM2, Qwen2.5 and Qwen3 checkpoints, on Linux, and the test suite runs
  on Linux, Windows and macOS.

[How nanoserve is tested](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md).

## Is it fast?

Fast enough to see what the techniques are worth. On the same laptop, for the same work:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/speed-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/speed-light.png" width="846" alt="Bar charts. Throughput on a laptop CPU: nanoserve 161.6 output tokens per second, transformers in batches of 16 49.5, transformers one by one 20.4. On a laptop GPU: 1,039.6, 337.4 and 36.6. Time to first token behind a shared prefix of 2,048 tokens: 3,155 ms without the prefix cache, 137 ms with it.">
  </picture>
</p>

It is not a fast engine for a GPU. There are no custom kernels, and vLLM or SGLang will leave it far behind.
And not every technique pays: with SmolLM2-135M drafting for SmolLM2-360M on a CPU, speculative decoding is
slower than plain decoding, although about half to three quarters of the drafts are accepted.
[All measurements, and how to repeat them](https://github.com/lu666by/nanoserve/blob/main/docs/benchmarks.md).

## Which one is for you?

There are other good small engines. This is what their own pages and sources said in December 2026:

| | nanoserve | [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | [mini-sglang](https://github.com/sgl-project/mini-sglang) | [tiny-llm](https://github.com/skyzh/tiny-llm) | [infviz](https://github.com/lucenity0/infviz) |
|---|---|---|---|---|---|
| made for | reading a server and watching it work | reading a fast engine | serving on NVIDIA GPUs with little code | a course in which you write the engine yourself | watching an engine think |
| runs on | CPU or GPU; Linux, Windows, macOS | NVIDIA GPU (needs flash-attn) | NVIDIA GPU, Linux | Apple silicon | CPU, NVIDIA GPU or Apple silicon |
| models | Llama, Qwen2, Qwen3 | Qwen3 | Llama 3, Qwen2.5, Qwen3, also MoE | Qwen3 | Llama, Qwen2 |
| OpenAI-compatible server | yes, with tool calling | no | yes | no | no, a page of its own |
| speculative decoding | yes | no | no | an optional chapter | yes |
| several GPUs | no | yes | yes | no | no |
| speed on a GPU | far from vLLM | on a par with vLLM, by its own benchmark | high, by its own benchmarks | not the point | not the point |
| replay of every step | yes, as a file without any text | no | no | no | yes, live too, with the text of every request |

If you just want to chat with a model on your own computer, take Ollama or llama.cpp, which are made for that. If
you want tokens per second from an NVIDIA GPU, take nano-vllm or mini-sglang, or the originals, vLLM and SGLang.
If you have a Mac and want to build an engine with your own hands, take the course. infviz goes
further than nanoserve in what you can look at: it shows the text, colours every block by its request and
compares two recordings. nanoserve is for you if you want one thing that you can read, run anywhere, put
behind your own OpenAI client, and look into when a request was slow.

## Limits

- For learning, experiments, tests and small deployments. It does not replace vLLM in production.
- No tensor parallelism, quantization, LoRA or images.
- No log-probabilities, penalties, JSON mode or forced tool calls: such requests get a 400 with the reason. Tool
  calls are understood in the Hermes `<tool_call>` format (Qwen, SmolLM2, Hermes), not in that of Llama 3.
- Llama, Qwen2 and Qwen3 only, without sliding-window attention; RoPE scaling `default`, `linear` and `llama3`.
- A recording says what the engine decided and how long each step took. It does not look inside a step: for the
  time of a single layer or kernel, use the PyTorch profiler.

## Documentation

- [Using nanoserve](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md): the server, tool calling, the
  command line, Python, recordings
- [Design notes](https://github.com/lu666by/nanoserve/blob/main/docs/design.md): the engine, file by file, and what is
  easy to get wrong
- [How it is tested](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md) and
  [benchmarks](https://github.com/lu666by/nanoserve/blob/main/docs/benchmarks.md)
- [Changelog](https://github.com/lu666by/nanoserve/blob/main/CHANGELOG.md)

To work on it:

```bash
git clone https://github.com/lu666by/nanoserve && cd nanoserve
pip install -e ".[dev]"
pytest -q
```

The ideas come from [vLLM](https://github.com/vllm-project/vllm) (PagedAttention, SOSP '23), Orca
(continuous batching, OSDI '22), [SGLang](https://github.com/sgl-project/sglang) (prefix caching),
Sarathi-Serve (chunked prefill, OSDI '24), and Leviathan et al. and Chen et al. (speculative decoding, 2023).

## License

[MIT](https://github.com/lu666by/nanoserve/blob/main/LICENSE)

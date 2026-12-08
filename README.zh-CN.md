# nanoserve

[![CI](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/nanoserve)](https://pypi.org/project/nanoserve/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[English](README.md) | **简体中文**

一个小而可读的大模型推理引擎。它实现了 vLLM 提速的几项关键技术：**PagedAttention、自动前缀缓存、带分块预填充的连续批处理、投机解码**，并提供 **OpenAI 兼容的流式服务**。引擎本体只有约 1,500 行纯 PyTorch，能在笔记本 CPU（以及 PyTorch 支持的任何设备）上运行 Llama、Qwen2、Qwen3 的权重，并且**逐 token 对拍 Hugging Face `transformers`**。

```bash
nanoserve serve Qwen/Qwen2.5-0.5B-Instruct --port 8000   # 首次自动下载，之后走缓存
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "用一句话解释分页注意力。"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## 为什么再写一个？

生产级引擎不适合拿来*学*推理服务是怎么工作的：vLLM 和 SGLang 有几十万行代码和自定义 CUDA 内核；精简复刻版又只能跑在 GPU 上（依赖 FlashAttention 或 Triton）。nanoserve 介于两者之间：

* **每个机制只有几百行**，按请求经过的顺序组织，[设计文档](docs/design.md)带着读代码；
* **能跑 PyTorch 的地方就能跑**，包括只有 CPU 的笔记本和 CI 机器，可以在调试器里单步看调度器的每个决策；
* **差分测试**：同一份随机权重分别过 nanoserve 和 `transformers`，logits 必须在浮点舍入范围内一致——覆盖每种架构、被切成不均匀分块的提示词，以及预填充和解码混在一起的批次。CI 里还会用真实权重再做一遍。

## 里面有什么

| | 位置 | 作用 |
|---|---|---|
| 分页 KV 缓存 | [`attention.py`](src/nanoserve/attention.py) | K/V 存放在固定大小的块里，块表把位置映射到块；不为每个请求预留空间，没有碎片。每步一个扁平的 token 批次；GQA 不复制 key。 |
| 模型 | [`model.py`](src/nanoserve/model.py) | Llama / Qwen2 / Qwen3（RoPE 含 Llama 3 缩放、Qwen3 的 q/k 归一化、偏置、共享词嵌入），直接加载 `*.safetensors`。 |
| 前缀缓存 | [`block_manager.py`](src/nanoserve/block_manager.py) | 满块用链式 BLAKE2b 哈希命名整个前缀；释放后的块在被淘汰前仍可命中（LRU，尾块先淘汰）。共享的系统提示词只算一次。 |
| 连续批处理 | [`scheduler.py`](src/nanoserve/scheduler.py) | 每步一个 token 预算，运行中的请求优先；长提示词被切块，不会卡住正在流式输出的请求；显存不够时抢占最年轻的请求，之后重算（大部分能从前缀缓存拿回）。 |
| 投机解码 | [`runner.py`](src/nanoserve/runner.py)、[`sampling.py`](src/nanoserve/sampling.py) | 小草稿模型提议 k 个 token，目标模型一次前向全部验证，拒绝采样保证输出分布与目标模型*完全一致*；草稿模型复用目标模型的块表。 |
| 采样 | [`sampling.py`](src/nanoserve/sampling.py) | temperature、top-k、top-p、min-p；每个请求有自己的随机数生成器，结果不受同批其他请求影响。 |
| 文本 | [`tokenizer.py`](src/nanoserve/tokenizer.py) | 用 Rust `tokenizers` 读 `tokenizer.json`，用 Jinja 渲染对话模板（运行时不需要 `transformers`）；流式反分词不会吐出半个字符或半个停止串。 |
| 服务 | [`server.py`](src/nanoserve/server.py) | `/v1/completions`、`/v1/chat/completions`（SSE 流式、`n`、`stop`、`seed`、含缓存命中数的 usage）、`/v1/models`、`/metrics`（Prometheus）；客户端断开即中止请求。 |
| 工具调用 | [`tools.py`](src/nanoserve/tools.py) | 请求里的 `tools` 交给模型自己的对话模板渲染；模型输出的 Hermes 风格 `<tool_call>` 块（Qwen2.5、Qwen3、SmolLM2、Hermes）转换成 OpenAI 的 `tool_calls`，流式也支持：普通文本边生成边转发，工具调用攒完整再发。 |

## 安装

```bash
pip install nanoserve
# 只有 CPU 的机器：先装体积小的 CPU 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

任何 Llama、Qwen2、Qwen3 权重都可以：直接写 Hugging Face Hub 仓库名，如 `Qwen/Qwen2.5-0.5B-Instruct`（只下载 `*.json`、`*.safetensors` 和分词器文件，存进标准的 Hugging Face 缓存；`--revision` 可固定分支、标签或提交），或者一个含 `config.json`、`*.safetensors`、`tokenizer.json` 的本地目录。

## 使用

**服务**：任何 OpenAI 客户端都能用，见上文。

```bash
nanoserve serve MODEL [--device cuda] [--kv-cache-memory 4GiB] \
    [--max-num-batched-tokens 1024] [--draft-model SMALL_MODEL --num-speculative-tokens 4]
```

**工具调用**：请求里的 `tools` 由模型自己的对话模板渲染，模型输出的 `<tool_call>` 块以 `tool_calls` 返回，流式和非流式都支持：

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

`tool_choice` 可以是 `"auto"` 或 `"none"`；nanoserve 没法强制模型调用工具，所以 `"required"` 和指定函数名会直接返回 400，而不是悄悄忽略。

**命令行跑一条提示词**

```bash
nanoserve generate HuggingFaceTB/SmolLM2-360M-Instruct --chat \
    --prompt "Write a haiku about the ocean." --draft-model HuggingFaceTB/SmolLM2-135M-Instruct
```

**Python**

```python
from nanoserve import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=32)
outputs = llm.chat(
    [[{"role": "user", "content": f"讲一个关于数字 {i} 的冷知识。"}] for i in range(32)],
    SamplingParams(max_tokens=64, temperature=0.7, seed=0),
)
print(outputs[0].text)
```

## 怎么知道它是对的？

推理服务的 bug 很少是崩溃，更多是掩码差一位，让模型悄悄变差一点。所以测试（157 个，笔记本上约 1 分钟）尽量拿独立实现做对照：

* **logits 与 `transformers` 一致**，误差约 1e-6。覆盖 Llama（Llama 3 RoPE 缩放）、带偏置和线性 RoPE 缩放的 Llama、Qwen2（共享词嵌入）、Qwen3（q/k 归一化、`head_dim ≠ hidden/heads`）。场景包括整段提示词、在已部分填充的缓存上分不均匀的块输入，以及一个同时含预填充、提示词中段分块和批量解码的扁平批次；块表故意打散。
* **资源吃紧时贪心输出仍与 `transformers.generate` 逐 token 相同**：6 个请求每个最多需要 64 个 token，KV 缓存只给 96 个 token，每步预算 16 个 token，抢占、重算、分块预填充都会发生。
* **前缀缓存只改变速度**：开关缓存，输出完全一样。
* **投机解码在贪心下精确**：k = 1、3、6 时与目标模型输出一致，抢占和前缀缓存同时发生时也一致。**在采样下保持分布**：统计检验验证拒绝采样器的输出分布等于目标分布；另一个测试截获引擎交给采样器的每一对 `(p, q)`，用 `transformers` 独立重算。
* **带种子的采样与批次无关**：同一个种子，单独跑和混在其他请求里跑，输出相同。
* **服务端用官方 `openai` 客户端测试**：流式与非流式一致、`n`、停止串、usage、错误响应，以及客户端断开后请求的 KV 块被释放。
* **CI 里用真实权重**：下载 SmolLM2-135M/360M、Qwen2.5-0.5B、Qwen3-0.6B，与 `transformers` 对比分词结果、渲染后的对话模板（包括带工具定义的）、logits 和 32 个 token 的贪心生成；支持工具的模型还要对天气问题给出一个能被解析的工具调用。
* **工具调用解析**：流式解析器在随机切分的文本上与整段解析逐一对比；服务端返回的 `tool_calls`（流式和非流式）都用官方客户端验证。

## 基准测试

数据来自一台笔记本：12 代 Intel Core CPU（PyTorch 用 14 个线程）和 RTX 3060 Laptop GPU，PyTorch 2.7.1。基准测试用随机权重，但形状与公开权重完全一致（速度与权重数值无关，也不用下载任何东西），并强制每个请求生成满 token 预算，保证各系统做的工作量相同。

**离线吞吐**（[`benchmarks/throughput.py`](benchmarks/throughput.py)）：提示词 32–512 个 token，输出 16–256 个 token，随机抽取。

| 配置 | nanoserve | HF `generate`，每批 16 个静态批处理 | HF `generate`，逐个请求 |
|---|---:|---:|---:|
| CPU，SmolLM2-135M 形状，fp32，32 个请求，共输出 4,637 个 token | **161.6 tok/s**（28.7 s） | 49.5 tok/s（93.8 s） | 20.4 tok/s（227.5 s） |
| GPU，Qwen2.5-0.5B 形状，bf16，64 个请求，共输出 7,471 个 token | **1,039.6 tok/s**（7.2 s） | 337.4 tok/s（22.1 s） | 36.6 tok/s（204.2 s） |

静态批处理要等批内最长的请求跑完，其他请求只能空等；连续批处理在下一步就把空出的位置补上，这里大约快 3 倍。CPU 上用 torch profiler 看，每步约 43% 的时间在线性层，14% 在注意力（SDPA），13% 在用 `index_select` 收集 K/V 块——这是没有融合内核的"参考实现"式 PagedAttention 要付的代价。

**前缀缓存**（[`benchmarks/prefix_cache.py`](benchmarks/prefix_cache.py)）：10 个请求依次到达，每个都是 2,048 个 token 的共享前缀加 32 个 token 的问题；CPU，SmolLM2-135M 形状。

| | 首 token 延迟 |
|---|---:|
| 关闭缓存 | 3,155 ms（10 次平均） |
| 开启缓存，第 1 个请求 | 2,975 ms |
| 开启缓存，第 2–10 个请求 | **137 ms**（平均），比关闭缓存快 23 倍 |

**投机解码**（[`benchmarks/spec_decode.py`](benchmarks/spec_decode.py)）需要真实的目标/草稿模型对，所以放在 [CI](https://github.com/lu666by/nanoserve/actions/workflows/ci.yml) 里跑：目标模型 SmolLM2-360M-Instruct，草稿模型 SmolLM2-135M-Instruct，8 条对话提示词，贪心解码，最多 96 个 token，一次一个请求，fp32，2 线程的 CI 机器。脚本同时检查输出与普通贪心解码完全相同。

| 每步草稿 token 数（k） | tokens/s | 加速比 | 草稿接受率 | 每次目标前向产出的 token |
|---:|---:|---:|---:|---:|
| –（不用草稿） | 12.3 | 1.00× | – | 1.00 |
| 2 | 8.8 | 0.72× | 73% | 2.45 |
| 4 | 9.5 | 0.77× | 57% | 3.26 |
| 6 | 8.8 | 0.72× | 48% | 3.81 |

草稿的接受率不低，每次目标前向最多产出 3.8 个 token，整体却变慢了。原因是这对模型在 CPU 上不适合做投机解码：135M 的草稿模型有 30 层，目标模型 32 层，单条请求时决定每步耗时的是逐层的固定开销而不是计算量，所以草稿走一步几乎和目标一样贵。只有当草稿一步比目标一步便宜得多时，投机解码才划算：层数少的草稿、大得多的目标模型，或者受显存带宽限制的 GPU。

## 工作原理

[设计文档](docs/design.md)按请求经过的顺序讲解引擎，重点是容易写错的细节：

* 为什么分块预填充需要*带偏移*的因果掩码（有缓存后 `is_causal=True` 是错的）；
* 为什么前缀缓存查找必须至少留一个提示词 token 不命中；
* 为什么准入时"已缓存但无人引用"的块也要算进空闲容量；
* 为什么抢占绝不能挑更老的请求（保证进展）；
* 草稿模型没有自己的块表，它的缓存怎么保持有效；
* 为什么流式输出要扣留 `len(stop) − 1` 个字符。

## 局限

nanoserve 适合学习、实验和小规模部署，不是 vLLM 的替代品：

* 没有自定义内核和 CUDA Graph：注意力用 `index_select` 收集块（"参考实现"式的 PagedAttention），在 GPU 上与 vLLM 差距很大；
* 不支持张量/流水线并行、量化、LoRA、多模态输入；
* 不支持 logprobs、惩罚项、约束解码（会返回 400）；工具调用只解析 Hermes 的 `<tool_call>` 格式，Llama 3.x 自己的 JSON 工具格式识别不了；
* 只支持 Llama、Qwen2、Qwen3；不支持滑动窗口注意力；RoPE 缩放只支持 `default`、`linear`、`llama3`。

## 参考

[vLLM](https://github.com/vllm-project/vllm)（PagedAttention，Kwon 等，SOSP '23）、[SGLang](https://github.com/sgl-project/sglang)（RadixAttention）、Orca（迭代级调度，OSDI '22）、Sarathi-Serve（分块预填充，OSDI '24）、[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 与 [gpt-fast](https://github.com/pytorch-labs/gpt-fast)（小而快的 GPU 引擎）、投机解码（Leviathan 等，ICML '23；Chen 等，2023）。

## 许可证

MIT

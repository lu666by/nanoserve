<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/banner-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/banner-zh-light.png" width="846" alt="nanoserve：小到一下午能读完、每一步都看得见的大模型推理引擎">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/nanoserve/actions/workflows/ci.yml"><img src="https://github.com/lu666by/nanoserve/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/nanoserve/"><img src="https://img.shields.io/pypi/v/nanoserve" alt="PyPI"></a>
  <a href="https://pypi.org/project/nanoserve/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 至 3.13"></a>
  <a href="https://github.com/lu666by/nanoserve/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="许可证：MIT"></a>
</p>

<p align="center"><a href="https://github.com/lu666by/nanoserve/blob/main/README.md">English</a> · <b>简体中文</b></p>

大模型服务器每时每刻都在做决定，而你一个也看不到：把新请求塞进正在运行的批次，把长提示词切成几段，按块分配内存，内存不够时再收回来。从外面看都一样：这次回答快，那次回答慢。

**nanoserve 是一个推理引擎，它把每一个决定连同原因都展示给你，而且小到可以读完。** 让 vLLM 跑得快的那几项技术（PagedAttention、前缀缓存、连续批处理、投机解码），它用 1,440 行纯 PyTorch 实现。它通过兼容 OpenAI 的接口运行 Llama、Qwen2、Qwen3 模型，笔记本的 CPU 就能跑，也能用显卡；单精度（float32）下做贪心解码，生成的 token 和 Hugging Face `transformers` 一模一样。

```bash
pip install nanoserve
nanoserve demo          # 不要模型，不要显卡，不用下载：生成下面这个页面
```

不想装，也可以[**在浏览器里直接点开这个页面**](https://lu666by.github.io/nanoserve/#lang=zh)，有导览一步步带着看。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/demo-zh-dark.webp">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/demo-zh-light.webp" width="846" alt="正在播放的一段运行记录。左边是 76 步里每一步计算的 token、12 个请求各一行，以及逐渐占满的 KV 缓存；右边用文字说明当前这一步，例如：report-1 需要 KV 块，但空闲的不够，于是最后加入的 chat-4 被抢占。">
  </picture>
  <br>
  <sub>12 个请求，一块很小的 KV 缓存，外加一个草稿模型。权重是随机的，所以回答没有意义；但谁等待、谁共用前缀、谁被抢占，都由真实的引擎决定。</sub>
</p>

## 它能告诉你什么

**请求为什么要等。** 调度器在做决定的那一刻就记下原因，页面照原样显示：token 预算用完了、批次满了、没有空闲的缓存块，或者这一步发生了抢占。没有任何事后猜测。

**内存用到哪里去了。** 每一步都能看到 KV 缓存的每一块：哪些只属于一个请求，哪些由几个请求共用，哪些已经空闲但还存着前缀，哪些缓存的前缀被覆盖了。

**这些技术各省了多少。** 有多少提示词 token 直接取自前缀缓存，有多少草稿 token 被接受，又有多少因为抢占算了两遍。

**回答在哪里卡住了。** 页面会找出两个 token 之间最长的一次停顿，点一下就打开造成它的那一步。

## 看看你自己的模型

启动服务器时加上 `--trace`，照常发请求，然后打开 `/trace`：

```bash
nanoserve serve HuggingFaceTB/SmolLM2-360M-Instruct --trace     # 然后打开 http://127.0.0.1:8000/trace
```

下面这次，SmolLM2-360M 正在笔记本 CPU 上回答八个人的问题，这时又有人发来一份 996 个 token 的文档：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/real-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/real-zh-light.png" width="846" alt="同样九个请求的两次记录，各约 14 秒。左：每步 1,024 个 token（默认），一步算完整份文档，用了 2.9 秒，八个回答同时停了这么久。右：每步 128 个 token，文档分九小段计算，两个 token 之间最长的停顿是 0.5 秒。">
  </picture>
</p>

左边，页面报告的最长停顿是 2.9 秒。点一下，就打开造成停顿的那一步：整份文档放得进 token 预算，于是一步就把它全部算完（橙色），八个回答（蓝色）都停下来等这一步。右边是加上 `--max-num-batched-tokens 128` 重启后，同样的请求再跑一次：文档分九段计算，每算一段，其他人都照样得到一个 token，正在进行的回答最长只停顿半秒。代价页面上也看得到：关于文档的回答从 2.9 秒推迟到 3.9 秒才开始。想在自己的服务器上试，运行 [`benchmarks/long_prompt.py`](https://github.com/lu666by/nanoserve/blob/main/benchmarks/long_prompt.py)。

一份记录就是一个 HTML 文件，不从任何地方加载内容。里面有模型名、请求编号和 token 数量，没有提示词、没有回答，也没有 token 编号，所以可以直接附在问题报告里。每一步只多花 0.1 到 0.2 毫秒，而且只保留最近 4,000 步，服务器可以一直开着它。[更多关于运行记录的说明](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md#recording-a-run)（英文）。

## 部署一个模型

```bash
nanoserve serve Qwen/Qwen2.5-0.5B-Instruct      # 首次运行时下载，之后用本地缓存
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "用一句话解释 PagedAttention。"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

支持 Llama、Qwen2、Qwen3 模型，来自 Hugging Face Hub 或本地目录都行。有流式输出、工具调用、`n`、`stop`、`seed`、`chat_template_kwargs` 和 Prometheus 指标，也有 [Python 接口和单条提示词的命令行](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md)。已知但不支持的参数（比如 JSON 模式、对数概率）会明确报错，不会悄悄忽略。

如果你要测试别的软件，又需要一个真实接口背后的真实模型，而机器上没有显卡，它也很合适：[whichmodel](https://github.com/lu666by/whichmodel) 和 [cachetap](https://github.com/lu666by/cachetap) 的自动测试用的就是 nanoserve。

没有显卡的机器，请先安装 PyTorch 的 CPU 版，体积小得多：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。

## 读代码

按请求经过的顺序排列。[设计文档](https://github.com/lu666by/nanoserve/blob/main/docs/design.md)（英文）按同样的顺序讲解这些文件，并说明哪些地方容易写错。

| 文件 | 行数 | 内容 |
|---|---:|---|
| [`scheduler.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/scheduler.py) | 142 | token 预算下的连续批处理、提示词分块，以及内存不够时谁让位 |
| [`block_manager.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/block_manager.py) | 161 | 按块管理、带引用计数的 KV 缓存；用链式哈希找到已有前缀的块 |
| [`attention.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/attention.py) | 117 | 在分散的块上做注意力，提示词分块和单个 token 拼成一个扁平批次 |
| [`model.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/model.py) | 164 | 一份模型定义覆盖 Llama、Qwen2、Qwen3；直接读取 `*.safetensors` |
| [`runner.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/runner.py) | 179 | 模型的一步，以及投机解码：第二个模型共用同一张块表 |
| [`sampling.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/sampling.py) | 110 | 整个批次一起做 temperature、top-k、top-p、min-p，不必给词表排序；拒绝采样 |
| [`engine.py`](https://github.com/lu666by/nanoserve/blob/main/src/nanoserve/engine.py) | 345 | 把这些串起来的主循环、停止条件，以及某一步出错时怎么办 |

行数只算代码，不含空行、注释和文档字符串。加上配置和请求状态，就是开头说的 1,440 行；分词器、服务器、工具调用、命令行和运行记录另算。

在任何笔记本上都能用调试器跟着走：在 `Scheduler.schedule` 里设一个断点，运行 `nanoserve demo`，上面那张图的每一步都会停下来。

## 结果对吗

推理引擎的错误很少表现为崩溃，更多是掩码差了一位，模型因此变差一点点，却没人发现。所以只要存在独立的实现，300 项测试就拿它来对照：

- 同样的权重，输出的 logits 和 `transformers` 一致：每种架构都测，提示词切成长短不一的几段也测，提示词和生成混在同一批里也测。
- 贪心解码的回答和 `transformers.generate` 完全相同，哪怕 KV 缓存小得多，请求不断被抢占、重算。这说的是 float32。显卡上默认用 bfloat16，舍入结果会随批次变化：最多 64 个 token 的回答，大约一半会在某处分岔；`transformers` 自己成批跑，也有差不多一半和逐条跑不同（[实测](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md#the-same-tokens)）。
- 投机解码得到的正是大模型自己的 token；采样时，分布与大模型相同。
- 随机运行的每一步，回放出来的状态都和引擎自己的状态比对。
- 自动测试还会用真实的 SmolLM2、Qwen2.5、Qwen3 模型在 Linux 上做同样的对照；测试集在 Linux、Windows、macOS 上都会运行。

[nanoserve 是怎么测试的](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md)（英文）。

## 跑得快吗

足够看出每项技术值多少。同一台笔记本，做同样的工作：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/speed-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/nanoserve/main/docs/assets/speed-zh-light.png" width="846" alt="条形图。笔记本 CPU 上每秒输出 token 数：nanoserve 161.6，transformers 每批 16 个 49.5，transformers 逐个处理 20.4。笔记本 GPU 上：1,039.6、337.4、36.6。共享 2,048 token 前缀时首个 token 的等待时间：没有前缀缓存 3,155 毫秒，有前缀缓存 137 毫秒。">
  </picture>
</p>

但它不是为显卡提速而做的：没有自己写的 CUDA 内核，vLLM 和 SGLang 会把它远远甩在后面。也不是每项技术都划算：在 CPU 上用 SmolLM2-135M 给 SmolLM2-360M 打草稿，虽然大约一半到四分之三的草稿被接受，投机解码仍然比普通解码慢。[全部测量数据和复现方法](https://github.com/lu666by/nanoserve/blob/main/docs/benchmarks.md)（英文）。

## 哪一个适合你

好的小型引擎不止这一个。下表依据它们各自的主页和源码（2026 年 12 月）：

| | nanoserve | [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | [mini-sglang](https://github.com/sgl-project/mini-sglang) | [tiny-llm](https://github.com/skyzh/tiny-llm) | [infviz](https://github.com/lucenity0/infviz) |
|---|---|---|---|---|---|
| 用途 | 读懂一个服务器，看着它工作 | 读懂一个很快的引擎 | 用很少的代码在 NVIDIA 显卡上部署 | 一门课，自己动手写引擎 | 观察引擎怎么思考 |
| 运行环境 | CPU 或显卡；Linux、Windows、macOS | NVIDIA 显卡（需要 flash-attn） | NVIDIA 显卡，Linux | 苹果芯片 | CPU、NVIDIA 显卡或苹果芯片 |
| 模型 | Llama、Qwen2、Qwen3 | Qwen3 | Llama 3、Qwen2.5、Qwen3，含 MoE | Qwen3 | Llama、Qwen2 |
| 兼容 OpenAI 的服务器 | 有，支持工具调用 | 无 | 有 | 无 | 无，用自己的网页 |
| 投机解码 | 有 | 无 | 无 | 选修章节 | 有 |
| 多张显卡 | 不支持 | 支持 | 支持 | 不支持 | 不支持 |
| 显卡上的速度 | 远不如 vLLM | 据其自测，与 vLLM 相当 | 据其自测，很高 | 不是重点 | 不是重点 |
| 逐步回放 | 有，存成不含文本的文件 | 无 | 无 | 无 | 有，还能实时看，并显示每个请求的文本 |

只想在自己的电脑上和模型聊天，用 Ollama 或 llama.cpp，它们就是为此而生。想在 NVIDIA 显卡上要速度，选 nano-vllm、mini-sglang，或者直接用 vLLM、SGLang。有 Mac，又想亲手写一个引擎，就去学那门课。论可看的内容，infviz 比 nanoserve 更多：它显示文本，用颜色区分每一块属于哪个请求，还能对比两次运行。如果你想要的是一个读得完、到处能跑、能接上自己的 OpenAI 客户端、请求变慢时还能看个究竟的引擎，那就选 nanoserve。

## 局限

- 适合学习、实验、测试和小规模部署，不能代替生产环境里的 vLLM。
- 没有张量并行、量化、LoRA，也不支持图片。
- 没有对数概率、重复惩罚、JSON 模式，也不能强制调用工具：这类请求会得到 400 和原因。工具调用只认 Hermes 的 `<tool_call>` 格式（Qwen、SmolLM2、Hermes），不认 Llama 3 自己的格式。
- 只支持 Llama、Qwen2、Qwen3，不支持滑动窗口注意力；RoPE 缩放只支持 `default`、`linear`、`llama3`。
- 运行记录说的是引擎做了什么决定、每一步用了多久，不深入一步之内。想知道某一层、某个算子的耗时，请用 PyTorch 的性能分析器。

## 文档

- [使用说明](https://github.com/lu666by/nanoserve/blob/main/docs/usage.md)（英文）：服务器、工具调用、命令行、Python、运行记录
- [设计文档](https://github.com/lu666by/nanoserve/blob/main/docs/design.md)（英文）：逐个文件讲解引擎，以及哪些地方容易写错
- [测试方法](https://github.com/lu666by/nanoserve/blob/main/docs/testing.md)和 [性能测量](https://github.com/lu666by/nanoserve/blob/main/docs/benchmarks.md)（英文）
- [更新日志](https://github.com/lu666by/nanoserve/blob/main/CHANGELOG.md)（英文）

参与开发：

```bash
git clone https://github.com/lu666by/nanoserve && cd nanoserve
pip install -e ".[dev]"
pytest -q
```

这些想法来自 [vLLM](https://github.com/vllm-project/vllm)（PagedAttention，SOSP '23）、Orca（连续批处理，OSDI '22）、[SGLang](https://github.com/sgl-project/sglang)（前缀缓存）、Sarathi-Serve（提示词分块，OSDI '24），以及 Leviathan 等人和 Chen 等人（投机解码，2023）。

## 许可证

[MIT](https://github.com/lu666by/nanoserve/blob/main/LICENSE)

# Using nanoserve

- [Models](#models)
- [Server](#server)
- [Tool calling](#tool-calling)
- [Chat template switches](#chat-template-switches)
- [Command line](#command-line)
- [Python](#python)
- [Recording a run](#recording-a-run)

## Models

Llama, Qwen2 and Qwen3 checkpoints work, but not quantized ones and not the mixture-of-experts
variants: those are refused with the reason when the model is loaded. Name a model by its Hugging Face Hub
repo id, such as `Qwen/Qwen2.5-0.5B-Instruct`, or by a local directory with `config.json`, `*.safetensors`
and `tokenizer.json`. From the Hub, only `*.json`, `*.safetensors` and the tokenizer files are
downloaded, into the usual Hugging Face cache; `--revision` pins a branch, tag or commit.

On a machine without a GPU, install the small CPU build of PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install nanoserve
```

## Server

```bash
nanoserve serve MODEL [--port 8000] [--device cuda] [--kv-cache-memory 4GiB] \
    [--max-num-batched-tokens 1024] [--draft-model SMALL_MODEL --num-speculative-tokens 4]
```

`nanoserve serve --help` lists every option. The server answers `/v1/chat/completions`,
`/v1/completions`, `/v1/models` and `/metrics` (Prometheus), so any OpenAI client works:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
```

Supported request fields: `messages` or `prompt`, `stream` and `stream_options`, `max_tokens` or
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `n`, `stop`, `stop_token_ids`,
`seed`, `ignore_eos`, `tools`, `tool_choice` (`auto`, `none`), `parallel_tool_calls` and
`chat_template_kwargs`. The usage includes the prompt tokens read from the prefix cache. Options that would
change the answer and that nanoserve lacks (log-probabilities, penalties, JSON mode, a forced tool call) are
refused with a 400 and the reason. Fields that it does not know at all are ignored. When a client
disconnects, its request is aborted and its memory freed.

## Tool calling

The request's `tools` are rendered by the model's own chat template, and the model's `<tool_call>`
blocks come back as `tool_calls`, streamed or not:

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

Ordinary text is streamed as it is generated; a call is held back until it is complete.
`tool_choice` may be `"auto"` or `"none"`: nanoserve cannot force a call, so `"required"` and named
functions get a 400. `parallel_tool_calls=False` returns the first call only. The format understood
is Hermes-style `<tool_call>` (Qwen2.5, Qwen3, SmolLM2, Hermes), not Llama 3.x's own JSON format.

## Chat template switches

They go through `chat_template_kwargs`, as in vLLM. This turns off Qwen3's thinking:

```python
client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

## Command line

```bash
nanoserve generate HuggingFaceTB/SmolLM2-360M-Instruct --chat \
    --prompt "Write a haiku about the ocean." --draft-model HuggingFaceTB/SmolLM2-135M-Instruct
```

## Python

```python
from nanoserve import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=32)
outputs = llm.chat(
    [[{"role": "user", "content": f"Give me a fun fact about the number {i}."}] for i in range(32)],
    SamplingParams(max_tokens=64, temperature=0.7, seed=0),
)
print(outputs[0].text)
```

`llm.generate(prompts, params)` takes plain prompts.

## Recording a run

The engine can write down what it does in every step, and turn that into a page that replays it:
which requests were in the batch, what each of them computed, how the KV cache was used, who had to
wait or was preempted, and why.

```bash
nanoserve demo                                   # a scripted run with a tiny random model
nanoserve serve MODEL --trace                    # then open http://127.0.0.1:8000/trace
nanoserve generate MODEL --prompt "Hello" --trace run.html
```

**The demo** takes the options of the scheduler, which makes it a good place to try them out:
`nanoserve demo --num-blocks 60` has room for everybody, so nobody is preempted;
`nanoserve demo --num-speculative-tokens 0` works without the draft model;
`nanoserve demo --max-num-batched-tokens 512` computes every prompt in one step.

**The server** records from the start and keeps the latest 4,000 steps. `/trace` shows them as they
were when you opened the page; reload it for newer ones. `/trace.json` is the same as data. Without
`--trace` neither address exists. They are as open as the rest of the server: whoever can send
requests to it can also read them.

**In Python**, attach a recorder to an engine whenever you like, also while it is running:

```python
from nanoserve import LLM, SamplingParams

llm = LLM("HuggingFaceTB/SmolLM2-360M-Instruct")
recorder = llm.engine.record(title="my experiment")  # max_steps=4000 unless you say otherwise
llm.generate(["Once upon a time"] * 8, SamplingParams(max_tokens=32))
recorder.save("run.html")  # or "run.json"
```

**The data.** `run.json` can be kept, compared or searched, and becomes a page with
`nanoserve trace run.json`. The head of
[`trace.py`](../src/nanoserve/trace.py) describes the format, field by field.

**What is in it.** Request ids, numbers of tokens, times, block numbers, the name and the shape of
the model, and the engine's settings. Not in it: prompts, answers, token ids, and the text of error
messages. The server makes the request ids itself; if you choose your own in Python, they will be in
the recording.

### Reading the page

| | |
|---|---|
| The numbers at the top | How the run went as a whole. **Longest pause** is the longest time between two tokens of the same answer, when its reader saw the text stop; click the line below it to go to the step that caused it. |
| Tokens computed in each step | How full each step was. A step up to the dashed line used the whole token budget, so somebody may have had to wait for the next one. |
| Requests, in order of arrival | One row per request: a thin line while it waits, green and orange for its prompt (from the prefix cache, computed), blue for its output, red when it was preempted, a black end when it finished. The numbers are prompt → output tokens. |
| KV cache blocks | How much of the memory was in use, shared, or free but still useful as a cached prefix. |
| Step N of M | What happened in this step and why, and every single block. Point at a request to see its blocks. |

Click or drag in a chart to go to a step, or use ← and →; the space bar plays the run. **steps /
time** switches the axis: by step, every step is equally wide; by time, a long step is a wide one,
which shows what your users waited for. Click a request to keep it marked, zoom with the buttons
or Ctrl and the mouse wheel. The address of the page holds the step, so a link to
`run.html#step=47` opens it there.

### What to do about what you see

| On the page | It means | Try |
|---|---|---|
| One long step, and everybody pauses | a big piece of a prompt was computed in it | a smaller `--max-num-batched-tokens`: shorter steps, and more of them |
| "the budget was used up", step after step | prompts arrive faster than they can be computed | a larger `--max-num-batched-tokens`, if longer pauses are acceptable |
| "the batch is full" | more requests than `--max-num-seqs` at once | a larger `--max-num-seqs`, if the KV cache has room |
| Preemptions, or "not enough free KV blocks" | the KV cache is too small for what runs at once | more `--kv-cache-memory`, or a smaller `--max-num-seqs`, so that requests wait instead of being computed twice |
| Few prompt tokens from the cache, although the prompts look alike | they differ near the beginning, or the prefix was overwritten | put what is always the same first; more `--kv-cache-memory` |
| Many rejected drafts | the draft model guesses badly here | fewer `--num-speculative-tokens`, another draft model, or none |

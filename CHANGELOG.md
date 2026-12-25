# Changelog

## 0.3.0 — 2026-12-25

You can watch the engine at work now: a recorder writes down what every step did and why, and a page
replays it. Sampling is many times faster, and a bad request no longer takes the server down.

### The flight recorder

- `nanoserve demo` serves a dozen requests with a tiny random model and writes a page that replays the
  run: who was in the batch, how prompts were cut into chunks, what came from the prefix cache, who was
  preempted for whom, which draft tokens were accepted, and what every KV cache block held. It needs no
  model, no GPU and no download.
- The same for your own model: `nanoserve serve MODEL --trace` and then `/trace` in a browser,
  `nanoserve generate MODEL ... --trace run.html`, or `engine.record()` in Python. `/trace.json` and
  `--trace run.json` give the data, and `nanoserve trace run.json` makes the page from it.
- The page names the longest pause between two tokens of an answer and opens the step that caused it.
- The reasons on the page are those the scheduler had. Prompts, outputs and token ids are not recorded.

### Faster sampling

- Temperature, top-k, top-p and min-p run on the whole batch at once, top-p looks at the
  1,024 most likely tokens before it sorts anything, and each token is drawn by inverting
  the cumulative distribution with one random number instead of `torch.multinomial`, which
  draws one per vocabulary entry. Sampling 16 requests with `top_p=0.9` from a
  151,936-token vocabulary is about 40 times as fast on a laptop CPU, 19 ms per step
  instead of 770 (`benchmarks/sampling.py`). End to end, 16 concurrent requests with
  `top_p=0.9` went from about 79 to 256 tokens/s on that CPU (SmolLM2-135M-Instruct) and
  from about 234 to 434 on its GPU (SmolLM2-360M-Instruct). **A given `seed` produces
  different text than in 0.2.0.**
- Requests admitted in the same step share their common prefix, so `n=8` or a batch behind
  one system prompt computes it once.
- Chat templates are compiled once, not for every request (49 ms → 1.5 ms for one of 4,200
  characters).
- A request gives up its draft tokens before another one is preempted to make room for them,
  and blocks that hold no cached prefix are reused before any that do.
- Loading in half precision no longer allocates a float32 copy first.

### A server that stays up

- A `seed` outside 64 bits killed the engine thread: every later request hung while
  `/health` still said `ok`. Such a request now gets a 400, no request can stop the thread,
  and if a bug ever does, clients get an error and `/health` answers 503.
- NaN, infinite and tiny temperatures no longer fail the other requests in the batch.
- After a failed step (out of memory, say) the prefix cache is dropped instead of trusted.
- A request cancelled before the engine picked it up is no longer generated to the end.
- NaN logits, as float16 overflow produces them, raise an error instead of decoding to an
  endless row of the same token.

### No more silently ignored settings

- `response_format` (JSON mode), `guided_*`, `structured_outputs`, `repetition_penalty`,
  `functions` and `min_tokens` are rejected with a 400, like the other unsupported
  parameters. `chat_template_kwargs` (`{"enable_thinking": false}` for Qwen3) and
  `parallel_tool_calls: false` are supported.
- `LLM(path, draft_model=..., tokenizer=...)` ignored both arguments when given a path, and
  `LLM(model, config, max_num_seqs=...)` ignored the keyword. They work now, and the draft
  may be a path or repo id everywhere.
- `--kv-cache-memory` includes the draft model's cache.
- Quantized checkpoints, sliding-window attention, other activations than SiLU and
  impossible engine settings are refused with a message that says so. The command line
  prints such messages without a traceback.

### Fixed

- `tokenizers` 1.0 (December 2026) has a new interface, and a new installation of 0.2.0 stops with an
  `AttributeError` when it loads a model. Both versions work now.
- Time to first token and latency, in `/metrics` and in `RequestOutput.metrics`, left out the time a
  request waited for the step that was running when it came in.
- `chat_template.jinja`, `additional_chat_templates/` and a named `tool_use` template are
  preferred the way `transformers` prefers them.
- Text that precedes a character cut in half by `max_tokens` is no longer lost.
- `LLM.generate` leaves nothing in the queue when a prompt is invalid or it is interrupted.
- Tool calls: `"arguments": null` becomes `{}`, an empty `<tool_call>[]</tool_call>` stays in
  the text, streaming resumes right after a block that is not a call, and whitespace before
  a pure call is dropped as in the non-streaming response.
- `best_of: 1` is accepted; `stream_options` and `stop_token_ids` of the wrong type get a 400.
- `nanoserve generate` no longer crashes on emoji when its output is redirected on Windows.
- `prompt_tokens_total` counts exactly the prompt tokens computed.

### Also new

- `--draft-revision`, `revision=` in `LLMEngine.from_pretrained`, Hub repo ids in
  `benchmarks/spec_decode.py`, and type information for users of the package (`py.typed`).
- `benchmarks/long_prompt.py` sends one long prompt among short chats to a running server and
  reports everybody's longest pause.
- The manual, the measurements and the description of the tests are pages of their own in `docs/`.

## 0.2.0 — 2026-12-08

- Hugging Face Hub repo ids wherever a checkpoint is expected: `nanoserve serve
  Qwen/Qwen2.5-0.5B-Instruct`, `--draft-model`, `LLM(...)`. Only configs, weights and
  tokenizer files are downloaded, into the standard Hugging Face cache; `--revision`
  pins a branch, tag or commit. A served repo id is also the default model name.
- Tool calling on `/v1/chat/completions`: `tools` are rendered by the model's chat
  template, Hermes-style `<tool_call>` blocks (Qwen2.5, Qwen3, SmolLM2, Hermes; one
  object or a list; `arguments` or `parameters`) come back as `tool_calls` with
  `finish_reason: "tool_calls"`, also when streaming. Ordinary text streams as it is
  generated and only a possible call is held back. Assistant `tool_calls` in the
  history are passed to the template with parsed arguments, as `transformers` does.
  `tool_choice` `"required"` or a named function is rejected (nanoserve cannot force
  a call).
- CI checks tool calling on real checkpoints: the template renders the tool schemas
  exactly as `transformers` does, and the model's greedy answer parses into a call.

## 0.1.0 — 2026-12-08

First release.

- Llama, Qwen2 and Qwen3 decoders that load Hugging Face `*.safetensors`
  checkpoints (RoPE default/linear/llama3, Qwen2 biases, Qwen3 q/k-norm, tied
  embeddings).
- Paged KV cache with one flat token batch per step; GQA without key copies.
- Automatic prefix caching with chained BLAKE2b block hashes and LRU eviction.
- Continuous batching under a token budget, chunked prefill, preemption by
  recompute.
- Speculative decoding with a draft model and rejection sampling.
- Sampling: temperature, top-k, top-p, min-p, per-request seeds.
- Streaming detokenization with stop strings; chat templates via Jinja.
- OpenAI-compatible server: `/v1/completions`, `/v1/chat/completions`
  (streaming, `n`, `stop`, `seed`, usage with cached tokens), `/v1/models`,
  `/metrics`; aborts on client disconnect.
- CLI: `nanoserve serve`, `nanoserve generate`.
- Differential tests against `transformers`; CI on Linux, Windows and macOS,
  plus a job that checks real checkpoints.

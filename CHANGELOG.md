# Changelog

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

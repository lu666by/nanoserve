# Changelog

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

# How nanoserve is tested

Serving bugs are rarely crashes. They are an off-by-one in a mask that makes the model slightly
worse, and nobody notices. So the tests compare nanoserve with an independent implementation
wherever there is one.

- **Logits match `transformers`** to about 1e-6 for Llama (with Llama 3 RoPE scaling), Llama with
  biases and linear RoPE scaling, Qwen2 (tied embeddings) and Qwen3 (q/k-norm,
  `head_dim ≠ hidden/heads`): for whole prompts, for prompts fed in uneven chunks on top of a
  partly filled cache, and for one flat batch that mixes prefills, mid-prompt chunks and batched
  decodes, with deliberately scattered block tables.
- **Greedy outputs are identical to `transformers.generate`** while the engine is starved: 96 tokens
  of KV cache for six requests that need up to 64 each, and 16 tokens per step, so that preemption,
  recomputation and chunked prefill all happen.
- **Prefix caching changes nothing but speed**: the same outputs with the cache on and off.
- **Speculative decoding is exact for greedy decoding**: identical to the target's own output for
  k = 1, 3 and 6, also under preemption and prefix caching. **For sampling it preserves the
  distribution**: one statistical test checks the rejection sampler against the target distribution,
  another intercepts every `(p, q)` pair the engine hands to the sampler and recomputes both with
  `transformers`.
- **Seeded sampling does not depend on the batch**: the same seed gives the same tokens alone or
  among other requests. The batched sampler is compared with a one-row-at-a-time version that sorts
  the whole vocabulary.
- **Failures stay contained**: a step that fails halfway leaves nothing wrong in the prefix cache (the
  outputs still equal `transformers.generate`), malformed requests get a 400 without disturbing the
  ones next to them, and a dead engine is reported, not waited for.
- **The server is tested with the official `openai` client**: streaming and not, `n`, stop strings,
  usage, error responses, and that a client that disconnects frees its request's KV blocks.
- **Tool calls** are parsed by a streaming parser that is checked against parsing the whole text, cut
  at random places, and the server's `tool_calls` (streamed and not) go through the official client.
- **A recording is the truth.** Random workloads with speculation, preemption, cancelled requests and
  failing steps are recorded and replayed, and the replayed batch, queue and KV cache must equal the
  engine's own in every step, and the sums its counters. The page's script goes through the same test
  in Node, and the sentences it says are compared word for word for a few small runs. Recording must
  not change a single token, and nothing from a prompt or an error message may end up in the file.
- **Real checkpoints in CI**: SmolLM2-135M and 360M, Qwen2.5-0.5B and Qwen3-0.6B are downloaded and
  compared with `transformers`: tokenizer ids, rendered chat templates (with tool schemas too),
  logits, and greedy generations of 32 tokens. The models that support tools must answer a weather
  question with a call that parses.
- **Installed as users do**: `transformers` holds `tokenizers` back, so one CI job installs nanoserve
  without it and gets the newest version of everything. It runs the tests that need no reference and
  asks a real model a question.

```bash
pip install -e ".[dev]"
pytest -q
```

## The same tokens?

In float32, yes. [`benchmarks/same_tokens.py`](../benchmarks/same_tokens.py) asks 100 short questions and
counts the greedy answers of up to 64 tokens that are the same, token for token, as those of
`transformers.generate` for one question at a time. nanoserve answers 16 at a time, in steps of 64
tokens, with a KV cache of 1,024 tokens, so requests are preempted and recomputed. For comparison,
`transformers` answers in batches of 16 as well. On an RTX 3060 Laptop GPU:

| | nanoserve | `transformers` in batches |
|---|---:|---:|
| SmolLM2-135M-Instruct, float32 | **100 of 100** | 100 of 100 |
| SmolLM2-360M-Instruct, float32 | **100 of 100** | 100 of 100 |
| SmolLM2-135M-Instruct, bfloat16 | 46 of 100 | 40 of 100 |
| SmolLM2-360M-Instruct, bfloat16 | 50 of 100 | 50 of 100 |

bfloat16, the default on a GPU, keeps only two or three digits of a number. How the last one is rounded
depends on the shape of the batch, and when two tokens are nearly equally likely, that decides which one
comes first. From there on the answers are different. Where nanoserve's answer left that of
`transformers`, the logits of the two tokens, as `transformers` computes them, were at most 0.25 apart.
`--dtype float32` avoids this, for twice the memory.

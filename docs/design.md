# nanoserve design notes

This document walks through the engine in the order a request meets it. Each
section names the file to read next; none of them is longer than a few
hundred lines. To see what the sections describe, run `nanoserve demo` and open
the page it writes: section 8 is about where that comes from.

```
 HTTP / Python API
        │  prompt, SamplingParams
        ▼
 ┌──────────────┐  add / abort   ┌───────────────────────────────────────────┐
 │ server.py    │ ─────────────▶ │ engine.py: LLMEngine.step()               │
 │ (asyncio)    │ ◀───────────── │   1. scheduler.schedule()   scheduler.py  │
 └──────────────┘  RequestOutput │   2. runner.execute()       runner.py     │
                   (per step)    │        └ model forward      model.py      │
                                 │            └ paged attention attention.py │
                                 │   3. append, stop, detokenize tokenizer.py│
                                 │   4. cache full blocks   block_manager.py │
                                 └───────────────────────────────────────────┘
```

## 1. The model reads and writes a paged KV cache — `model.py`, `attention.py`

The decoder is the Llama family skeleton (pre-norm RMSNorm, rotary position
embeddings, grouped-query attention, SwiGLU MLP) with the per-architecture
details that matter for exactness:

| | Llama | Qwen2 | Qwen3 |
|---|---|---|---|
| q/k/v bias | `attention_bias` | always | `attention_bias` |
| o_proj bias | `attention_bias` | never | `attention_bias` |
| q/k RMSNorm before RoPE | – | – | per head |
| RoPE scaling | default, linear, llama3 | default | default |
| tied embeddings | optional | optional | optional |

Module names mirror `transformers`, so a checkpoint loads with
`load_state_dict`. The model is built on the `meta` device and materialised
with `to_empty`, so no time goes into random initialisation of weights that
are about to be overwritten. One gotcha: `to_empty` gives tied parameters
separate storage, so the `lm_head`/`embed_tokens` tie has to be restored
after loading.

### Paged KV cache

Each layer's cache is `[num_blocks, block_size, kv_heads, head_dim]` for K
and for V. A sequence's *block table* lists the blocks it owns; the token at
position `p` lives in row `p % block_size` of block `table[p // block_size]`.
Blocks are allocated one at a time as a sequence grows, so there is no
per-request reservation of `max_model_len` slots and no fragmentation: the
waste is at most `block_size - 1` slots per sequence.

### One flat batch per step

There is no batch dimension. A step's tokens from all sequences are
concatenated into one `[num_tokens]` vector (`attention.build_batch`). Every
non-attention operation — embeddings, projections, MLPs, norms — runs on the
flat batch as one large matrix multiplication, which is where batching
gets its speed. Rotary embeddings use each token's own position.

Attention is the only operation that needs to know where one sequence ends:

* **K/V writes.** `slot_mapping[i]` is the cache row of token `i`; one
  `index_copy_` per layer scatters all new keys and values.
* **Sequences with several new tokens** (prompt chunks, speculative
  verification) gather their blocks and run `scaled_dot_product_attention`
  with an explicit causal mask that is *offset* by the number of cached
  tokens: query `i` of a chunk starting at position `s` sees keys `0..s+i`.
  PyTorch's `is_causal=True` aligns the mask to the top-left corner, which is
  wrong as soon as a cache is involved.
* **Sequences with one new token** (plain decoding) are batched into a single
  SDPA call over a `[batch, max_blocks * block_size]` key range with a
  padding mask.

Grouped-query attention never materialises repeated keys. The `group` query
heads that share a KV head are folded into the query-length dimension:
`[n, kv_heads * group, d]` becomes `[kv_heads, group * n, d]`, and the causal
mask is tiled `group` times along its rows. For decoding the folded group
simply *is* the query-length dimension.

This is the gather-based PagedAttention that vLLM's documentation calls the
reference implementation: correct and portable, and on a GPU slower than a
kernel that reads blocks in place. On a CPU the gather is a modest share of
the step time (see [benchmarks.md](benchmarks.md)); the projections dominate.

## 2. Blocks, reference counts and prefix caching — `block_manager.py`

`BlockPool` owns the blocks. Every block has a reference count; blocks with
no references sit in an `OrderedDict` used as an LRU free queue.

A **full** block gets a hash: BLAKE2b over the parent block's hash and the
block's own token ids. Chaining makes the hash name the whole prefix — two
blocks with the same 16 tokens after different prefixes hash differently.
Full blocks are registered in a `hash → block` map as soon as a step is
scheduled that computes their K/V values.

When a request finishes, its blocks are released but **not wiped**: they
keep their hash and stay findable until the memory is needed for something
else. A new request walks its own block hashes and takes every leading block
that is in the map (`get_computed_blocks`). That is all automatic prefix
caching is; it shares memory too, since the hit blocks are referenced, not
copied.

Details that are easy to get wrong:

* **Never hit the whole prompt.** The logits of the last prompt token are
  needed to sample, so at most `num_tokens - 1` tokens may come from the
  cache. A prompt of exactly `k` full blocks recomputes its last block.
* **Hits can cost capacity.** A cached block with no references sits in the
  free queue. Taking it removes it from there, so admission must count those
  blocks against the free space — otherwise the allocation that follows can
  evict a block the request has just claimed.
* **Allocation is all-or-nothing.** `allocate_slots` checks capacity first
  and touches nothing on failure, so the scheduler can try a request and move
  on.
* **Eviction order.** A request releases its blocks tail first. The free
  queue evicts from the front, so a sequence's private tail goes before the
  prefix that other requests are likely to share. Blocks without a hash (a
  half-filled last block) hold nothing worth keeping and go to the very front.
* **Sharing within a step.** `n = 8` puts eight copies of a prompt into the
  same step. They still compute it once, because blocks are registered when the
  step is scheduled, not when it is done, and every layer writes all new K/V
  before it reads any. The price: if the step fails, those blocks hold garbage
  under a valid name, so a failed step forgets the whole prefix cache
  (`Scheduler.restart_all`).
* **Only real tokens are registered.** With speculative decoding the cache
  briefly holds K/V for draft tokens that are later rejected; registration
  uses the number of *accepted* tokens (and, with a draft model, the minimum
  over both models' caches).

## 3. Continuous batching under a token budget — `scheduler.py`

The scheduler is iteration-level (Orca): requests join and leave the batch at
every step. There are no prefill and decode phases; every step distributes a
budget of `max_num_batched_tokens`:

1. **Running requests first**, oldest first. A decoding request costs one
   token (or `1 + k` when speculating); a request still in its prompt gets
   the next chunk, as large as the remaining budget allows. A 10k-token
   prompt is therefore spread across steps (chunked prefill, as in
   Sarathi-Serve) instead of stalling every request that is already
   streaming.
2. **Waiting requests next**, in arrival order, while the budget and
   `max_num_seqs` allow. Admission first looks the prompt up in the prefix
   cache; only the uncached remainder costs budget.

**Preemption.** If a running request needs a block and none is free, the
*youngest* running request is preempted: its blocks are freed, its state is
reset to "nothing computed", and it goes to the front of the waiting queue.
It is recomputed later from its prompt plus the tokens it had generated —
which usually hits the prefix cache, since its blocks were just released
with their hashes intact. No new requests are admitted in a step that had to
preempt. Draft tokens never cause a preemption: a request that gets no block
for them decodes without them.

Preemption never targets an older request for a younger one, which
guarantees progress: the oldest request can always finish, because
`max_model_len` is capped at the size of the whole cache.

**Determinism across preemption.** Each request samples from its own
`torch.Generator`, which only advances when that request samples a token.
Recomputing a preempted request's prefix draws no random numbers, so, apart
from [rounding](testing.md#the-same-tokens), a seeded request produces the same
tokens whether or not it was preempted and whatever else shares its batches
(`test_seeded_sampling_does_not_depend_on_the_batch`).

## 4. Speculative decoding — `runner.py`, `sampling.py`

A small draft model proposes `k` tokens; the target checks them all in one
forward pass. Decoding on a CPU (and on a GPU at small batch sizes) is
memory-bound: scoring `k + 1` tokens costs the target barely more than
scoring one, so every accepted draft token is close to free.

Per step, for a request that is decoding:

1. **Draft catch-up and proposals.** The draft first processes the tokens it
   has not seen — one normally, two after a step in which all proposals were
   accepted (it never saw the last proposal) — and samples `d₁` from its
   distribution `q₁`. Then `k - 1` more single-token passes give `d₂ … d_k`.
   Draft passes are batched across requests.
2. **Verification.** The target runs on `[x, d₁, …, d_k]`, where `x` is the
   last real token, producing `p₁ … p_{k+1}`.
3. **Rejection sampling** (Leviathan et al. 2023, Chen et al. 2023). Keep
   `dᵢ` with probability `min(1, pᵢ(dᵢ) / qᵢ(dᵢ))`. At the first rejection,
   sample a replacement from `norm(max(0, pᵢ − qᵢ))` and stop. If all `k`
   survive, sample a bonus token from `p_{k+1}`.

The emitted tokens are distributed exactly as if the target had sampled them
one by one. For greedy decoding `p` and `q` are one-hot, the test reduces to
"accept while the draft agrees with the target's argmax", and the output is
token-for-token the target's greedy output. Temperature, top-k, top-p and
min-p are applied to both distributions before the test, so the guarantee
covers the processed distribution the user asked for.

**Bookkeeping.** With `n` tokens before the step and `m` proposals accepted,
the target's cache is valid for `n + m` positions and the draft's for
`min(n + m, n + k − 1)`. Rejected positions are simply overwritten later.

**Sharing the block table.** The draft has its own K/V tensors but uses the
target's block tables, so the block manager, the prefix cache and the
scheduler know nothing about it. The price is that the draft must keep its
cache complete: prompt chunks are fed to both models in lockstep, and a
prefix-cache hit is only registered once both caches hold the block.

**Testing it.** Two tests together establish correctness:

* `test_rejection_sampling_preserves_the_target_distribution` draws 30,000
  samples with random `p` and `q` and checks the emitted distribution against
  `p` within four standard errors;
* `test_rejection_sampler_sees_correctly_aligned_distributions` intercepts
  every `(p, q)` the engine passes to the sampler and recomputes both
  independently with `transformers`, so an off-by-one between positions,
  models or requests cannot hide behind the statistics.

A draft may have a smaller vocabulary than the target (checkpoints pad it
differently). Its missing logits count as `-inf`, and a token it does not know
is fed to it as some other token: that can cost acceptance, never correctness.

## 5. Sampling — `sampling.py`

Logits are processed in float32: temperature, then top-k, then top-p (drop a
token once the mass ranked above it reaches `top_p`, matching
`transformers`), then min-p. Greedy rows become one-hot; greedy-only batches
skip all of it for one `argmax`.

The obvious implementation — sort each row, call `torch.multinomial` — costs
0.7 s per step for 16 requests and a 151,936-token vocabulary, many times the
forward pass. Three things bring that down to 19 ms
([`benchmarks/sampling.py`](../benchmarks/sampling.py)):

* the whole batch is processed at once, each row with its own settings;
* top-p takes the 1,024 most likely tokens, which nearly always contain the
  nucleus. Whether they do is known for certain — the mass above the last of
  them has reached `top_p` — and rows where they do not look at more;
* a token is drawn by inverting the cumulative distribution with one uniform
  random number. `multinomial` draws one per vocabulary entry. The sums need
  float64: in float32, tens of thousands of tokens at 1e-9 each add nothing to
  a sum near 1 and could never be sampled.

A tiny temperature would overflow `logits / T`. Shifting the largest logit to 0
first makes that impossible, and the result tends to greedy as it should.

## 6. Text — `tokenizer.py`

Tokenization uses the Rust `tokenizers` library directly on
`tokenizer.json`; chat templates are rendered with a Jinja environment that
mirrors `transformers` (`trim_blocks`, `lstrip_blocks`, loop controls,
`tojson`, `raise_exception`, `strftime_now`). A checkpoint can carry several
templates; which one is used follows `transformers` too: `chat_template.jinja`
wins over `tokenizer_config.json`, and a template named `tool_use` renders the
requests that offer tools. The real-checkpoint CI job
asserts that rendered templates and token ids are identical to
`transformers` for every model it tests.

**Streaming detokenization** has two traps. Byte-level vocabularies split
one character over several tokens, so decoding a token on its own produces
U+FFFD; SentencePiece-style decoders drop the leading space of the first
token in a decode call. `IncrementalDetokenizer` re-decodes a short window
that starts a few tokens back (seeded with the end of the prompt), emits
only the difference, and waits while the text ends in an incomplete
character. If the request ends there, everything before that character is
still sent.

**Stop strings** are matched on decoded text, searching only the region a
new token can affect. While a request runs, the last
`len(longest stop string) − 1` characters are held back, so a client never
receives half of a stop string that is then retracted.

## 7. Serving — `server.py`, `tools.py`

The engine is synchronous; a thread loops over `step()`. HTTP handlers run on
an asyncio loop and talk to the engine thread through a locked inbox
(new requests, aborts) and per-request `asyncio.Queue`s filled with
`call_soon_threadsafe`. PyTorch releases the GIL inside kernels, so the event
loop stays responsive while the model runs.

* `/v1/completions` and `/v1/chat/completions`, streaming (SSE) or not,
  `n > 1`, `stop`, `seed`, `stream_options.include_usage`, plus
  `top_k`, `min_p`, `ignore_eos`, `stop_token_ids`.
* `usage.prompt_tokens_details.cached_tokens` reports prefix-cache hits.
* Tool calling on `/v1/chat/completions`: `tools` go into the chat template,
  and Hermes-style `<tool_call>` blocks are returned as OpenAI `tool_calls`
  (streamed too: prose streams live and only a possible call is held back).
* `chat_template_kwargs` are passed to the template, which is how clients turn
  off Qwen3's thinking; `parallel_tool_calls: false` returns the first call only.
* Unsupported parameters (`logprobs`, penalties, `response_format`, `guided_*`,
  forced `tool_choice`, …) are rejected with a 400 instead of silently ignored.
* One request cannot hurt the others. Everything a client controls is checked
  before it reaches the engine thread. A step that fails anyway fails the
  requests in it and the thread goes on; should the thread itself die, waiting
  clients get an error and `/health` turns into a 503.
* A client that disconnects is aborted; its blocks are freed at the next
  step (`test_client_disconnect_aborts_the_request`).
* `/metrics` exports Prometheus counters, gauges and TTFT/latency histograms.

## 8. The flight recorder: `trace.py`, `trace.html`

`engine.record()` attaches a recorder that writes down every step, and
`recorder.save("run.html")` makes a page that replays them. Sections 2 to 4
are about decisions that leave no mark on the output: a request that waited
behind a long prompt, or was preempted and computed twice, is only slow. The
recorder says which it was.

**Reasons are noted where they arise.** When the scheduler stops admitting
requests it says why (`held_back`: the budget, the batch size, the blocks or a
preemption), and so it does when a request gets fewer tokens than it could have
used (`cut_by`) or loses its blocks (`Preemption.needed_by`). The recorder
copies this. Neither it nor the page ever concludes a reason from numbers. The
one thing that the page works out itself is where to look first: the longest
pause between two tokens of a request, and the step in which that request lost
its blocks or, if it did not, the step that took longest.

**Only changes are written down.** A step touches the blocks of the requests in
it and no others, so the recorder notes who took which blocks, who gave some
back, and which cached prefixes were overwritten. `BlockMap` rebuilds the whole
cache from that, once in Python and once in the page. The pool is read as a
whole only when a recording starts and after a failed step, when the engine
itself starts over. So the cost of a step does not depend on the size of the
cache.

**The last few thousand steps are kept.** A step that is forgotten is first
applied to the cache the trace starts from, so what is left still replays
correctly, and a server can record for as long as it runs.

**Nobody waits.** The engine thread files a finished step under a lock, and a
reader copies the list of steps under the same lock. A filed step is never
changed again, so all the slow work, such as writing out the JSON, happens
outside it.

**No text.** Traces are made to be sent to somebody else, so prompts, outputs
and token ids stay out of them, and of an exception only the type is noted,
because its message might quote a prompt. Request ids are in them.

**Testing it.** `tests/test_trace.py` runs random workloads with speculation,
preemption, cancelled requests and failing steps, and compares the replayed
cache, batch and queue with the real ones while the model runs and after every
step. The script of the page goes through the same test in Node, and the sums
in a trace must be those of the engine's counters. What the page says about a
few small runs is compared word for word.

## 9. What is deliberately missing

* **Custom kernels and CUDA graphs.** The point is readability and running
  anywhere PyTorch runs. On a GPU a fused paged-attention kernel and CUDA
  graphs for decode steps would be the next things to add.
* **Tensor/pipeline parallelism, quantization, LoRA, multimodal inputs.**
* **logprobs, penalties, guided decoding and JSON mode.** Tool calling
  supports Hermes `<tool_call>` blocks with `tool_choice` `"auto"` or `"none"`;
  forced tool calls and non-Hermes tool formats (e.g. Llama 3.x JSON) are not
  implemented.
* **Sliding-window attention** (Qwen2's optional `use_sliding_window`) and
  RoPE variants other than default/linear/llama3 (YaRN, dynamic NTK).
* **Swapping to CPU memory on preemption.** Recompute plus the prefix cache
  covers most of the benefit with none of the bookkeeping.

## References

* Kwon et al., *Efficient Memory Management for Large Language Model Serving
  with PagedAttention*, SOSP 2023 — vLLM.
* Yu et al., *Orca: A Distributed Serving System for Transformer-Based
  Generative Models*, OSDI 2022 — iteration-level scheduling.
* Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with
  Sarathi-Serve*, OSDI 2024 — chunked prefill.
* Zheng et al., *SGLang: Efficient Execution of Structured Language Model
  Programs*, 2024 — RadixAttention prefix caching.
* Leviathan, Kalman, Matias, *Fast Inference from Transformers via
  Speculative Decoding*, ICML 2023.
* Chen et al., *Accelerating Large Language Model Decoding with Speculative
  Sampling*, 2023.

"""``nanoserve demo``: a small scripted workload to look at with the flight recorder.

Nothing is downloaded.  The model is tiny and its weights are random, so what it writes means
nothing, and the draft model is a noisy copy of it, so that the two agree on part of the tokens.
Everything else is real: who waits, who shares a prefix, who is preempted and which draft tokens
are accepted is decided by the engine that serves any other model.
"""

from __future__ import annotations

import copy

import torch

from .config import EngineConfig, ModelConfig
from .engine import LLMEngine
from .model import CausalLM
from .sampling import SamplingParams

#: Small enough that everything the page explains happens within a few seconds.
SETTINGS = {
    "block_size": 16,
    "num_blocks": 41,
    "max_num_seqs": 5,
    "max_num_batched_tokens": 80,
    "num_speculative_tokens": 3,
}

#: The first tokens of every "chat": the same system prompt, six blocks long.
SYSTEM_PROMPT = 96

#: name, step before which it arrives, prompt tokens, tokens to generate
WORKLOAD = (
    ("chat-1", 0, 110, 60),
    ("chat-2", 0, 118, 40),
    ("report-1", 4, 330, 44),
    ("chat-3", 8, 105, 70),
    ("chat-4", 12, 126, 48),
    ("code-1", 16, 150, 72),
    ("chat-5", 20, 113, 56),
    ("chat-6", 22, 121, 64),
    ("code-2", 30, 120, 60),
    ("chat-7", 40, 108, 44),
    ("chat-8", 48, 136, 40),
    ("report-2", 54, 240, 36),
)


def models() -> tuple[CausalLM, CausalLM]:
    """The model and its draft model."""
    config = ModelConfig.from_dict(
        {
            "model_type": "llama",
            "vocab_size": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 1024,
        }
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        model = CausalLM(config).eval()
        draft = copy.deepcopy(model)
        for weight in draft.parameters():
            weight.add_(0.8 * weight.std() * torch.randn_like(weight))
    return model, draft


def run(config: EngineConfig) -> LLMEngine:
    """Serve the workload and return the engine with its recorder."""
    model, draft = models()
    engine = LLMEngine(model, config, draft_model=draft)
    engine.record(title="nanoserve demo: a tiny model with random weights")
    rng = torch.Generator().manual_seed(0)
    system = torch.randint(model.config.vocab_size, (SYSTEM_PROMPT,), generator=rng).tolist()
    coming = list(WORKLOAD)
    step = 0
    while coming or engine.has_unfinished_requests():
        while coming and coming[0][1] <= step:
            name, _, length, max_tokens = coming.pop(0)
            prompt = system if name.startswith("chat") else []
            own = (length - len(prompt),)
            prompt = prompt + torch.randint(model.config.vocab_size, own, generator=rng).tolist()
            params = SamplingParams(max_tokens=max_tokens, seed=step, ignore_eos=True)
            engine.add_request(prompt, params, name)
        engine.step()
        step += 1
    return engine

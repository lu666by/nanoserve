"""Model and engine configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

SUPPORTED_ARCHITECTURES = ("llama", "qwen2", "qwen3")

_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def parse_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    try:
        return _DTYPES[value.lower()]
    except KeyError:
        raise ValueError(f"unknown dtype {value!r}; choose from {sorted(_DTYPES)}") from None


def _as_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(int(v) for v in value)


def _refuse_unsupported(d: dict[str, Any]) -> None:
    """Refuse settings that would silently change what the model computes if ignored."""
    if quantization := d.get("quantization_config"):
        method = quantization.get("quant_method", "unknown method")
        raise ValueError(
            f"quantized checkpoints ({method}) are not supported; use the original weights"
        )
    activation = d.get("hidden_act", "silu")
    if activation not in ("silu", "swish"):
        raise ValueError(f"unsupported hidden_act {activation!r}; nanoserve supports 'silu'")
    # Qwen2 and Qwen3 can restrict the layers from max_window_layers on to a sliding window.
    # A window as long as the context restricts nothing.
    window = d.get("sliding_window") if d.get("use_sliding_window") else None
    kinds = d.get("layer_types") or [
        "sliding_attention" if i >= int(d.get("max_window_layers", 28)) else "full_attention"
        for i in range(int(d["num_hidden_layers"]))
    ]
    if (
        window is not None
        and window < int(d.get("max_position_embeddings", 4096))
        and "sliding_attention" in kinds
    ):
        raise ValueError("sliding-window attention (use_sliding_window) is not supported")


@dataclass(frozen=True)
class ModelConfig:
    """The architecture of a decoder-only transformer, parsed from ``config.json``.

    Llama, Qwen2 and Qwen3 share one skeleton (pre-norm RMSNorm, rotary
    embeddings, grouped-query attention, SwiGLU MLP) and differ in details:
    Qwen2 has biases on the q/k/v projections, Qwen3 normalizes queries and
    keys per head before applying rotary embeddings.
    """

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict[str, Any] | None
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool
    qk_norm: bool
    mlp_bias: bool = False
    bos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any], generation: dict[str, Any] | None = None) -> ModelConfig:
        model_type = d.get("model_type", "")
        if model_type not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"unsupported model_type {model_type!r}; "
                f"nanoserve supports {SUPPORTED_ARCHITECTURES}"
            )
        _refuse_unsupported(d)
        num_heads = int(d["num_attention_heads"])
        head_dim = d.get("head_dim") or int(d["hidden_size"]) // num_heads
        # transformers >= 5 stores rotary settings in `rope_parameters`;
        # older checkpoints use `rope_theta` and `rope_scaling`.
        if d.get("rope_parameters"):
            rope = dict(d["rope_parameters"])
            theta = float(rope.get("rope_theta", 10000.0))
            scaling = rope if rope.get("rope_type", "default") != "default" else None
        else:
            theta = float(d.get("rope_theta", 10000.0))
            scaling = d.get("rope_scaling") or None
        if scaling is not None:
            scaling = dict(scaling)
            scaling.setdefault("rope_type", scaling.get("type", "default"))
        eos = set(_as_tuple(d.get("eos_token_id")))
        if generation:
            eos |= set(_as_tuple(generation.get("eos_token_id")))
        return cls(
            model_type=model_type,
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_layers=int(d["num_hidden_layers"]),
            num_heads=num_heads,
            num_kv_heads=int(d.get("num_key_value_heads") or num_heads),
            head_dim=int(head_dim),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=theta,
            rope_scaling=scaling,
            max_position_embeddings=int(d.get("max_position_embeddings", 4096)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            attention_bias=model_type == "qwen2" or bool(d.get("attention_bias", False)),
            qk_norm=model_type == "qwen3",
            mlp_bias=bool(d.get("mlp_bias", False)),
            bos_token_id=d.get("bos_token_id"),
            eos_token_ids=tuple(sorted(eos)),
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> ModelConfig:
        path = Path(path).expanduser()
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        gen_path = path / "generation_config.json"
        generation = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else None
        return cls.from_dict(config, generation)

    @property
    def kv_bytes_per_token(self) -> int:
        """Bytes of K and V cache per token across all layers, per byte of dtype."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim


@dataclass
class EngineConfig:
    """Knobs of the serving engine.

    ``num_blocks=None`` sizes the paged KV cache from ``kv_cache_memory``,
    which covers the draft model's cache too when there is one.
    ``max_num_batched_tokens`` is the per-step token budget shared by
    prefill chunks and decodes (chunked prefill keeps long prompts from
    stalling running requests).
    """

    block_size: int = 16
    num_blocks: int | None = None
    kv_cache_memory: int = 1 << 30
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 1024
    max_model_len: int | None = None
    enable_prefix_caching: bool = True
    device: str = "cpu"
    dtype: str | torch.dtype = "float32"
    seed: int = 0
    revision: str | None = None
    # speculative decoding
    draft_model: str | Path | None = None
    draft_revision: str | None = None
    num_speculative_tokens: int = 4  # 0 turns the draft model off

    def __post_init__(self) -> None:
        minimum = {
            "block_size": 1,
            "num_blocks": 1,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 1,
            "max_model_len": 2,  # one prompt token and one generated token
            "num_speculative_tokens": 0,
        }
        for name, low in minimum.items():
            value = getattr(self, name)
            if value is not None and value < low:
                raise ValueError(f"{name} must be at least {low}, not {value}")

    def resolve_num_blocks(self, model: ModelConfig, draft: ModelConfig | None = None) -> int:
        if self.num_blocks is not None:
            return self.num_blocks
        itemsize = torch.empty((), dtype=parse_dtype(self.dtype)).element_size()
        per_token = model.kv_bytes_per_token + (draft.kv_bytes_per_token if draft else 0)
        per_block = per_token * itemsize * self.block_size
        if self.kv_cache_memory < per_block:
            raise ValueError(
                f"kv_cache_memory={self.kv_cache_memory:,} bytes is less than one block of "
                f"{self.block_size} tokens ({per_block:,} bytes)"
            )
        return self.kv_cache_memory // per_block

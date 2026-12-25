"""Configurations: what is refused, and what the command line makes of it."""

from __future__ import annotations

import io
import json
import shutil
import sys

import pytest
import torch

from nanoserve import EngineConfig, ModelConfig, load_model
from nanoserve.__main__ import main, parse_bytes
from nanoserve.model import rope_inv_freq

QWEN2 = dict(
    model_type="qwen2",
    vocab_size=320,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=1024,
)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"model_type": "mamba"}, "unsupported model_type"),
        ({"quantization_config": {"quant_method": "gptq", "bits": 4}}, "gptq"),
        ({"hidden_act": "gelu"}, "hidden_act 'gelu'"),
        ({"use_sliding_window": True, "sliding_window": 64, "max_window_layers": 1}, "sliding"),
        (
            {
                "use_sliding_window": True,
                "sliding_window": 64,
                "layer_types": ["full_attention", "sliding_attention"],
            },
            "sliding",
        ),
    ],
)
def test_models_that_would_be_computed_wrongly_are_refused(extra, message):
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_dict({**QWEN2, **extra})


@pytest.mark.parametrize(
    "extra",
    [
        {"use_sliding_window": False, "sliding_window": 64, "max_window_layers": 1},
        {"use_sliding_window": True, "sliding_window": 64, "max_window_layers": 2},  # no layer
        {"use_sliding_window": True, "sliding_window": 1024, "max_window_layers": 0},  # no limit
        {"quantization_config": None, "hidden_act": "silu"},
    ],
)
def test_harmless_settings_are_accepted(extra):
    assert ModelConfig.from_dict({**QWEN2, **extra}).num_layers == 2


@pytest.mark.parametrize(
    "bad",
    [
        dict(block_size=0),
        dict(num_blocks=0),
        dict(max_num_seqs=0),
        dict(max_num_batched_tokens=0),
        dict(max_model_len=1),
        dict(num_speculative_tokens=-1),
    ],
)
def test_impossible_engine_settings(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        EngineConfig(**bad)


def test_kv_cache_memory_must_hold_a_block():
    config = EngineConfig(kv_cache_memory=4)  # someone forgot the GiB
    with pytest.raises(ValueError, match="less than one block"):
        config.resolve_num_blocks(ModelConfig.from_dict(QWEN2))


def test_half_precision_weights_keep_exact_rotary_frequencies(qwen2):
    path, hf = qwen2
    model = load_model(path, torch.bfloat16, "cpu")
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.testing.assert_close(
        model.model.embed_tokens.weight, hf.model.embed_tokens.weight.to(torch.bfloat16)
    )
    assert torch.equal(model.inv_freq, rope_inv_freq(model.config))  # float32


# -- the command line ----------------------------------------------------------


def test_sizes():
    assert parse_bytes("512MiB") == 512 << 20
    assert parse_bytes("2GB") == 2 * 10**9
    assert parse_bytes("1e9") == 10**9


def test_generate_prints_text_a_code_page_cannot_hold(qwen2, monkeypatch):
    """Redirected output on a Chinese Windows is GBK, which has no U+FFFD and no emoji."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="gbk"))
    argv = ["generate", str(qwen2[0]), "--prompt", "🚀", "--max-tokens", "40", "--seed", "1"]
    assert main([*argv, "--temperature", "1.5", "--num-blocks", "64"]) == 0
    sys.stdout.flush()
    assert raw.getvalue().decode("gbk").strip()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--max-num-seqs", "0"], "max_num_seqs must be at least 1"),
        (["--kv-cache-memory", "4"], "less than one block"),
        (["--draft-model", "no/such/draft"], "neither a checkpoint directory"),
        (["--temperature", "nan"], "temperature"),
        (["--max-model-len", "4"], "the limit is 3"),
    ],
)
def test_mistakes_get_a_message_and_not_a_traceback(qwen2, capsys, args, message):
    with pytest.raises(SystemExit) as info:
        main(["generate", str(qwen2[0]), "--prompt", "hello there, world", *args])
    assert info.value.code == 2
    assert message in capsys.readouterr().err


def test_unsupported_checkpoints_get_a_message(qwen2, tmp_path, capsys):
    shutil.copytree(qwen2[0], tmp_path / "ck")
    config = json.loads((tmp_path / "ck/config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "awq"}
    (tmp_path / "ck/config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["generate", str(tmp_path / "ck"), "--prompt", "x"])
    assert "quantized checkpoints (awq)" in capsys.readouterr().err

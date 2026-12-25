from __future__ import annotations

import json
import shutil

import pytest

from nanoserve import SamplingParams, Tokenizer
from nanoserve.tokenizer import IncrementalDetokenizer, render_chat_template

TEXTS = [
    "plain ascii text, with punctuation!",
    "你好，世界。这是一个测试。",
    "emoji 🚀✨ and accents: Grüße aus Köln",
    "mixed 中文 and English and 🤖 robots",
]


@pytest.fixture(scope="module")
def tok(qwen2):
    return Tokenizer.from_pretrained(qwen2[0])


@pytest.mark.parametrize("text", TEXTS)
def test_incremental_detokenizer_is_lossless(tok, text):
    ids = tok.encode(text)
    detok = IncrementalDetokenizer(tok, [], SamplingParams())
    pieces = []
    for token in ids:
        detok.push(token)
        pieces.append(detok.take(finished=False))
    pieces.append(detok.take(finished=True))
    assert "".join(pieces) == text
    assert all("�" not in piece for piece in pieces)


def test_metaspace_leading_spaces_survive():
    """SentencePiece-style decoders strip the first token's space; the window must not."""
    from tokenizers import Tokenizer as Rust
    from tokenizers import decoders, models, pre_tokenizers, trainers

    rust = Rust(models.BPE(unk_token="<unk>"))
    rust.pre_tokenizer = pre_tokenizers.Metaspace()
    rust.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>"], show_progress=False)
    rust.train_from_iterator(["the cat sat on the mat with another cat"] * 10, trainer)
    tok = Tokenizer(rust)
    prompt, completion = tok.encode("the cat"), tok.encode(" sat on the mat")
    detok = IncrementalDetokenizer(tok, prompt, SamplingParams())
    for token in completion:
        detok.push(token)
    expected = tok.decode(prompt + completion)[len(tok.decode(prompt)) :]
    assert detok.take(finished=True) == expected == " sat on the mat"


def test_stop_string_is_never_streamed(tok):
    text = "abc STOP def"
    params = SamplingParams(stop=["STOP"])
    detok = IncrementalDetokenizer(tok, [], params)
    streamed, matched = "", None
    for token in tok.encode(text):
        matched = detok.push(token)
        if matched:
            break
        streamed += detok.take(finished=False)
        assert "S" not in streamed
    assert matched == "STOP"
    streamed += detok.take(finished=True)
    assert streamed == detok.text == "abc "


def test_chat_template_rendering(tok):
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    text = tok.apply_chat_template(messages)
    assert text == (
        "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tok.encode_chat(messages)
    assert ids.count(tok.token_to_id("<|im_start|>")) == 3


def test_text_before_a_cut_character_is_kept():
    """Some tokens hold a whole character and the first byte of the next one."""

    class Bytes:
        vocab = (b"a", "好".encode() + "你".encode()[:1], "你".encode()[1:])

        def decode(self, ids, skip_special_tokens=True):
            return b"".join(self.vocab[i] for i in ids).decode("utf-8", "replace")

    def run(ids, **params):
        detok = IncrementalDetokenizer(Bytes(), [0], SamplingParams(**params))
        streamed = ""
        for token in ids:
            detok.push(token)
            streamed += detok.take(finished=False)
        streamed += detok.take(finished=True)
        assert streamed == detok.text
        return streamed

    assert run([1, 2]) == "好你"
    assert run([1]) == "好"  # max_tokens cut the second character in half
    assert run([1], stop=["好"]) == ""


@pytest.fixture
def checkpoint(qwen2, tmp_path):
    """Writes chat templates the ways checkpoints do; returns what each request would render."""

    def write(config=None, files=()):
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(qwen2[0] / name, tmp_path / name)
        settings = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
        settings["chat_template"] = config
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
        for name in files:
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"file {path.stem}", encoding="utf-8")
        return tmp_path

    return write


NAMED = [
    {"name": "tool_use", "template": "named tool_use"},
    {"name": "default", "template": "named"},
]


@pytest.mark.parametrize(
    ("config", "files", "plain", "with_tools"),
    [
        ("inline", [], "inline", "inline"),
        (NAMED, [], "named", "named tool_use"),
        ("inline", ["chat_template.jinja"], "file chat_template", "file chat_template"),
        (
            NAMED,
            ["chat_template.jinja", "additional_chat_templates/tool_use.jinja"],
            "file chat_template",
            "file tool_use",
        ),
    ],
)
def test_the_same_template_is_chosen_as_in_transformers(
    checkpoint, config, files, plain, with_tools
):
    from transformers import AutoTokenizer

    path = checkpoint(config, files)
    tok, ref = Tokenizer.from_pretrained(path), AutoTokenizer.from_pretrained(path)
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    for kwargs, expected in (({}, plain), ({"tools": tools}, with_tools)):
        assert tok.apply_chat_template(messages, **kwargs) == expected
        assert ref.apply_chat_template(messages, tokenize=False, **kwargs) == expected


def test_template_helpers():
    template = (
        "{% if messages|length > 1 %}{{ raise_exception('one message only') }}{% endif %}"
        "{{ messages[0] | tojson }}"
    )
    assert render_chat_template(template, [{"content": "ü"}]) == '{"content": "ü"}'
    from jinja2 import TemplateError

    with pytest.raises(TemplateError, match="one message only"):
        render_chat_template(template, [{}, {}])

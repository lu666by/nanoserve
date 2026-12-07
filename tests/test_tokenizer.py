from __future__ import annotations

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


def test_template_helpers():
    template = (
        "{% if messages|length > 1 %}{{ raise_exception('one message only') }}{% endif %}"
        "{{ messages[0] | tojson }}"
    )
    assert render_chat_template(template, [{"content": "ü"}]) == '{"content": "ü"}'
    from jinja2 import TemplateError

    with pytest.raises(TemplateError, match="one message only"):
        render_chat_template(template, [{}, {}])

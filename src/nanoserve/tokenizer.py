"""Tokenization, chat templates, and streaming detokenization.

Uses the Rust ``tokenizers`` library on a checkpoint's ``tokenizer.json`` and
renders chat templates with Jinja the way ``transformers`` does, so serving
needs neither ``transformers`` nor a Python tokenizer class.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from .sampling import SamplingParams


def _token_text(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("content")
    return value


class Tokenizer:
    def __init__(
        self,
        tokenizer: Any,
        config: dict[str, Any] | None = None,
        chat_template: str | None = None,
        tool_template: str | None = None,
    ) -> None:
        """``tool_template`` replaces ``chat_template`` in requests that offer tools."""
        # Since tokenizers 1.0, a tokenizer is compiled before it encodes.
        self._tok = tok = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        config = config or {}
        self.bos_token = _token_text(config.get("bos_token"))
        self.eos_token = _token_text(config.get("eos_token"))
        self.chat_template = chat_template
        self.tool_template = tool_template
        self.eos_token_id = self.token_to_id(self.eos_token) if self.eos_token else None
        added = tok.added_tokens if hasattr(tok, "added_tokens") else tok.get_added_tokens_decoder()
        self.special_ids = frozenset(tid for tid, token in added.items() if token.special)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> Tokenizer:
        from tokenizers import Tokenizer as RustTokenizer

        path = Path(path).expanduser()
        tok = RustTokenizer.from_file(str(path / "tokenizer.json"))
        config_path = path / "tokenizer_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        templates = _chat_templates(path, config)
        default = templates.get("default") or next(iter(templates.values()), None)
        return cls(tok, config, default, templates.get("tool_use"))

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size(with_added_tokens=True))

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return str(self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        template = self.chat_template
        if tools is not None and self.tool_template:
            template = self.tool_template
        if not template:
            raise ValueError("this tokenizer has no chat template")
        return render_chat_template(
            template,
            messages,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token or "",
            eos_token=self.eos_token or "",
            tools=tools,
            **kwargs,
        )

    def encode_chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> list[int]:
        # The template already spells out BOS and friends.
        return self.encode(self.apply_chat_template(messages, **kwargs), add_special_tokens=False)


def _chat_templates(path: Path, config: dict[str, Any]) -> dict[str, str]:
    """A checkpoint's chat templates by name, with the precedence ``transformers`` uses.

    ``chat_template.jinja`` and ``additional_chat_templates/*.jinja`` win over
    ``tokenizer_config.json``, which holds one template or a list of named ones.
    """
    files = {p.stem: p for p in sorted((path / "additional_chat_templates").glob("*.jinja"))}
    if (path / "chat_template.jinja").exists():
        files["default"] = path / "chat_template.jinja"
    if files:
        return {name: file.read_text(encoding="utf-8") for name, file in files.items()}
    template = config.get("chat_template")
    if isinstance(template, list):
        return {t["name"]: t["template"] for t in template}
    return {"default": template} if template else {}


def render_chat_template(template: str, messages: Sequence[dict[str, Any]], **context: Any) -> str:
    """Render a Hugging Face chat template with a ``transformers``-compatible environment."""
    return str(_compile_template(template).render(messages=list(messages), **context))


@functools.lru_cache(maxsize=8)  # compiling one takes longer than rendering it a hundred times
def _compile_template(template: str) -> Any:
    from jinja2 import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    def tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: Any = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env.from_string(template)


class IncrementalDetokenizer:
    """Turns a growing list of token ids into text, one safe piece at a time.

    Decoding one token at a time is wrong in two ways: byte-level vocabularies
    split one character over several tokens (decoding half of it yields
    U+FFFD), and SentencePiece-style decoders drop the leading space of the
    first token they see.  So the decoder always re-decodes a small window
    that starts a few tokens back and only emits the part that changed, and
    holds text back while it ends in an incomplete character.

    Stop strings are matched on the decoded text.  While a request runs, the
    last ``len(longest stop string) - 1`` characters are held back too, so a
    client never receives the first half of a stop string.
    """

    CONTEXT = 5

    def __init__(
        self, tokenizer: Tokenizer, prompt_ids: Sequence[int], params: SamplingParams
    ) -> None:
        self.tokenizer = tokenizer
        self.skip_special = params.skip_special_tokens
        self.ids = list(prompt_ids[-self.CONTEXT :])
        self.prefix_offset = 0
        self.read_offset = len(self.ids)
        self.text = ""
        self.stop = list(params.stop)
        self.holdback = max((len(s) for s in self.stop), default=1) - 1
        self.include_stop = params.include_stop_str_in_output
        self.emitted = 0

    def push(self, token_id: int) -> str | None:
        """Add one token; return the stop string it completed, if any."""
        self.ids.append(token_id)
        return self._decode_new()

    def _decode_new(self, last: bool = False) -> str | None:
        decode = self.tokenizer.decode
        prefix = decode(self.ids[self.prefix_offset : self.read_offset], self.skip_special)
        full = decode(self.ids[self.prefix_offset :], self.skip_special)
        if last:  # nothing will complete the final character: keep what comes before it
            full = full.rstrip("�")
        if len(full) <= len(prefix) or full.endswith("�"):
            return None  # nothing printable yet
        before = len(self.text)
        self.text += full[len(prefix) :]
        self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
        if self.stop:
            # Only text that could contain a *new* match needs searching.
            begin = max(0, before - self.holdback)
            hits = [(i, s) for s in self.stop if (i := self.text.find(s, begin)) >= 0]
            if hits:
                at, stop = min(hits)
                self.text = self.text[: at + (len(stop) if self.include_stop else 0)]
                return stop
        return None

    def take(self, finished: bool) -> str:
        """Text produced since the last call that is safe to send."""
        if finished:
            self._decode_new(last=True)
        end = len(self.text) if finished else max(self.emitted, len(self.text) - self.holdback)
        delta = self.text[self.emitted : end]
        self.emitted = end
        return delta

"""Tool calls in the Hermes format, as OpenAI ``tool_calls``.

Qwen2.5, Qwen3, SmolLM2, Hermes and most of their fine-tunes are trained to
call a tool by writing::

    <tool_call>
    {"name": "get_weather", "arguments": {"city": "Paris"}}
    </tool_call>

The chat template puts the tool schemas into the prompt; this module turns the
generated text back into structured calls -- for a finished completion with
:func:`parse_tool_calls`, and while streaming with :class:`ToolCallStream`,
which forwards ordinary text as soon as it is safe to and holds back anything
that may be the start of a call.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CLOSE", "OPEN", "ToolCall", "ToolCallStream", "parse_tool_calls"]

OPEN, CLOSE = "<tool_call>", "</tool_call>"


@dataclass
class ToolCall:
    name: str
    arguments: str  # JSON text, as the OpenAI API carries it
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:24]}")

    def to_openai(self, index: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }
        if index is not None:
            out = {"index": index, **out}
        return out


def _calls_in(body: str) -> list[ToolCall] | None:
    """The calls inside one ``<tool_call>`` block, or ``None`` if it is not one."""
    try:
        value = json.loads(body)
    except ValueError:
        return None
    items = value if isinstance(value, list) else [value]  # SmolLM2 writes a list
    if not items:
        return None
    calls = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None
        args = item.get("arguments", item.get("parameters"))
        if args is None:  # a function without parameters: clients expect an object
            args = {}
        if isinstance(args, str):
            try:
                json.loads(args)
            except ValueError:
                return None
            text = args
        else:
            text = json.dumps(args, ensure_ascii=False)
        calls.append(ToolCall(item["name"], text))
    return calls


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Split generated text into ``(content, calls)``.

    A block that does not hold valid JSON naming a function stays in the
    content verbatim, so nothing the model wrote is lost.  An unterminated
    final block (the model hit ``max_tokens``, or ended with EOS right after
    the JSON) is accepted if its JSON is complete.
    """
    content: list[str] = []
    calls: list[ToolCall] = []
    pos = 0
    while (start := text.find(OPEN, pos)) >= 0:
        content.append(text[pos:start])
        end = text.find(CLOSE, start)
        stop = len(text) if end < 0 else end
        found = _calls_in(text[start + len(OPEN) : stop].strip())
        block_end = len(text) if end < 0 else end + len(CLOSE)
        if found is None:
            content.append(text[start:block_end])
        else:
            calls.extend(found)
        pos = block_end
    content.append(text[pos:])
    joined = "".join(content)
    return (joined.strip() if calls else joined), calls


def _partial_suffix(text: str, marker: str) -> int:
    """Length of the longest suffix of *text* that is a proper prefix of *marker*."""
    for n in range(min(len(text), len(marker) - 1), 0, -1):
        if marker.startswith(text[-n:]):
            return n
    return 0


class ToolCallStream:
    """Incremental :func:`parse_tool_calls` for one streamed choice.

    ``feed()`` returns the text that can be sent as ``content`` right away.
    Leading whitespace is held until prose or a call arrives so a pure tool
    call matches :func:`parse_tool_calls`.  Closed ``<tool_call>`` blocks that
    are not valid calls are flushed verbatim so streaming resumes immediately;
    from the first valid call on, trailing text is held for ``finish()``.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._emitted_prose = False
        self._calls: list[ToolCall] = []

    def feed(self, text: str) -> str:
        self._pending += text
        if self._calls:
            return ""
        out: list[str] = []
        while self._pending:
            start = self._pending.find(OPEN)
            if start < 0:
                keep = _partial_suffix(self._pending, OPEN)
                cut = len(self._pending) - keep
                safe = self._pending[:cut]
                if self._emitted_prose or safe.strip():
                    out.append(safe)
                    self._pending = self._pending[cut:]
                    if safe.strip():
                        self._emitted_prose = True
                break
            before = self._pending[:start]
            end = self._pending.find(CLOSE, start)
            if end < 0:
                if self._emitted_prose or before.strip():
                    out.append(before)
                    self._pending = self._pending[start:]
                    self._emitted_prose = True
                break
            block_end = end + len(CLOSE)
            found = _calls_in(self._pending[start + len(OPEN) : end].strip())
            if found is None:
                out.append(self._pending[:block_end])
                self._pending = self._pending[block_end:]
                self._emitted_prose = True
                continue
            lead = before if self._emitted_prose else before.lstrip()
            if lead:
                out.append(lead)
                if lead.strip():
                    self._emitted_prose = True
            self._calls.extend(found)
            self._pending = self._pending[block_end:]
            break
        return "".join(out)

    def finish(self) -> tuple[str, list[ToolCall]]:
        pending, self._pending = self._pending, ""
        if not self._calls and OPEN not in pending:
            return pending, []
        content, more = parse_tool_calls(pending)
        calls = [*self._calls, *more]
        self._calls = []
        if not calls:
            return pending, []
        return (content.rstrip() if self._emitted_prose else content.strip()), calls

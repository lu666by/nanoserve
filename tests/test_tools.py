"""Tool calling (Hermes format) and Hub repo ids."""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any

import pytest

from nanoserve import EngineConfig, LLMEngine
from nanoserve.engine import RequestOutput
from nanoserve.hub import ALLOW_PATTERNS, is_repo_id, resolve_model
from nanoserve.server import OpenAIServer
from nanoserve.tools import ToolCallStream, parse_tool_calls

from .conftest import running

openai = pytest.importorskip("openai")

CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n'
    "</tool_call>"
)
SCRIPT = "Let me check.\n" + CALL
WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather in a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
# A minimal Hermes-style template: tool schemas in a system turn, past calls
# rendered back as <tool_call> blocks, tool results as their own turns.
HERMES = (
    "{% if tools %}<|im_start|>system\n<tools>{% for t in tools %}\n{{ t | tojson }}{% endfor %}"
    "\n</tools><|im_end|>\n{% endif %}"
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{% for c in m.tool_calls or [] %}<tool_call>\n"
    '{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}'
    "\n</tool_call>{% endfor %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


# -- parsing -----------------------------------------------------------------


def test_plain_text_has_no_calls() -> None:
    assert parse_tool_calls("Hello <tool") == ("Hello <tool", [])


def test_a_call_after_some_text() -> None:
    content, calls = parse_tool_calls(SCRIPT)
    assert content == "Let me check."
    assert [c.name for c in calls] == ["get_weather"]
    assert json.loads(calls[0].arguments) == {"city": "Paris", "unit": "celsius"}
    assert calls[0].id.startswith("call_")


def test_parallel_calls_list_format_and_parameters_alias() -> None:
    second = (
        '<tool_call>\n[{"name": "a", "arguments": {}}, {"name": "b", "parameters": {"x": 1}}]\n'
        "</tool_call>"
    )
    content, calls = parse_tool_calls(CALL + "\n" + second)
    assert content == ""
    assert [c.name for c in calls] == ["get_weather", "a", "b"]
    assert json.loads(calls[2].arguments) == {"x": 1}
    assert len({c.id for c in calls}) == 3


def test_unterminated_call_is_accepted_when_its_json_is_complete() -> None:
    content, calls = parse_tool_calls(CALL.removesuffix("\n</tool_call>"))
    assert content == ""
    assert calls[0].name == "get_weather"


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\nnot json\n</tool_call> and then some",
        '<tool_call>\n{"name": "get_weather", "argu',  # cut off by max_tokens
        '<tool_call>\n{"arguments": {}}\n</tool_call>',  # no function name
        '<tool_call>\n{"name": "f", "arguments": "{not json"}\n</tool_call>',
        "<tool_call>\n[]\n</tool_call>",
    ],
)
def test_blocks_that_are_not_calls_stay_in_the_content(text: str) -> None:
    assert parse_tool_calls(text) == (text, [])


@pytest.mark.parametrize("fields", ['"name": "now"', '"name": "now", "arguments": null'])
def test_a_call_without_arguments_has_an_empty_object(fields: str) -> None:
    (call,) = parse_tool_calls(f"<tool_call>{{{fields}}}</tool_call>")[1]
    assert (call.name, call.arguments) == ("now", "{}")


def _chunks(text: str, rng: random.Random) -> list[str]:
    cuts = sorted(rng.sample(range(1, len(text)), min(len(text) - 1, rng.randint(1, 12))))
    return [text[i:j] for i, j in zip([0, *cuts], [*cuts, len(text)], strict=True)]


@pytest.mark.parametrize("seed", range(40))
def test_streaming_agrees_with_parsing_the_whole_text(seed: int) -> None:
    rng = random.Random(seed)
    text = rng.choice(["Sure. ", "", "<tool <tool_c "]) + CALL + rng.choice(["", " ok", CALL])
    stream = ToolCallStream()
    emitted = "".join(stream.feed(piece) for piece in _chunks(text, rng))
    rest, calls = stream.finish()
    content, expected = parse_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [(c.name, c.arguments) for c in expected]
    assert " ".join((emitted + rest).split()) == " ".join(content.split())


@pytest.mark.parametrize("seed", range(20))
def test_streaming_text_without_calls_passes_through_unchanged(seed: int) -> None:
    rng = random.Random(seed)
    text = "a <tool or <tool_c, <tool_callx> and <tool_call is not a call... <tool"
    stream = ToolCallStream()
    emitted = "".join(stream.feed(piece) for piece in _chunks(text, rng))
    rest, calls = stream.finish()
    assert (emitted + rest, calls) == (text, [])
    assert not emitted.endswith("<tool")  # held back until it was clearly not a call


def test_streaming_resumes_after_invalid_tool_call_block() -> None:
    stream = ToolCallStream()
    emitted = stream.feed("before <tool_call>not json</tool_call>")
    assert emitted == "before <tool_call>not json</tool_call>"
    assert stream.feed(" after") == " after"
    assert stream.finish() == ("", [])


def test_streaming_strips_leading_whitespace_before_pure_tool_call() -> None:
    stream = ToolCallStream()
    emitted = stream.feed("\n  ") + stream.feed(CALL)
    rest, calls = stream.finish()
    assert emitted == "" and rest == ""
    assert [c.name for c in calls] == ["get_weather"]


# -- the chat endpoint ---------------------------------------------------------


class ScriptedEngine:
    """Stands in for ``AsyncEngine``: answers with ``script``, three characters at a time."""

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self.script = SCRIPT
        self.prompts: list[list[int]] = []

    async def generate(self, prompt_ids: list[int], params: Any, request_id: str) -> Any:
        self.prompts.append(list(prompt_ids))
        pieces = [self.script[i : i + 3] for i in range(0, len(self.script), 3)]
        text = ""
        for k, piece in enumerate(pieces):
            text += piece
            last = k == len(pieces) - 1
            yield RequestOutput(
                request_id, list(prompt_ids), [0] * (k + 1), text, [0], piece, last,
                "stop" if last else None,
            )  # fmt: skip
            await asyncio.sleep(0)

    def prompt(self) -> str:
        return self.engine.tokenizer.decode(self.prompts[-1], skip_special_tokens=False)


@pytest.fixture(scope="module")
def tool_server(qwen2):
    engine = LLMEngine.from_pretrained(
        qwen2[0], EngineConfig(block_size=4, num_blocks=256, max_model_len=1000)
    )
    engine.tokenizer.chat_template = HERMES
    scripted = ScriptedEngine(engine)
    with running(OpenAIServer(scripted, "tiny").app) as base:  # type: ignore[arg-type]
        yield openai.OpenAI(base_url=base + "/v1", api_key="-", max_retries=0), scripted


ASK = [{"role": "user", "content": "What's the weather in Paris?"}]


def test_tool_call_response(tool_server) -> None:
    client, scripted = tool_server
    scripted.script = SCRIPT
    choice = client.chat.completions.create(model="tiny", messages=ASK, tools=WEATHER).choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == "Let me check."
    (call,) = choice.message.tool_calls
    assert call.type == "function"
    assert call.function.name == "get_weather"
    assert json.loads(call.function.arguments) == {"city": "Paris", "unit": "celsius"}
    assert '"name": "get_weather"' in scripted.prompt()  # the schema reached the template


def test_streamed_tool_call(tool_server) -> None:
    client, scripted = tool_server
    scripted.script = SCRIPT
    content, calls, finish = "", {}, None
    for chunk in client.chat.completions.create(
        model="tiny", messages=ASK, tools=WEATHER, stream=True
    ):
        delta = chunk.choices[0].delta
        content += delta.content or ""
        for tc in delta.tool_calls or []:
            entry = calls.setdefault(tc.index, {"id": tc.id, "name": "", "arguments": ""})
            entry["name"] += tc.function.name or ""
            entry["arguments"] += tc.function.arguments or ""
        finish = chunk.choices[0].finish_reason or finish
    assert content.strip() == "Let me check."
    assert "<tool" not in content
    assert finish == "tool_calls"
    assert calls[0]["name"] == "get_weather"
    assert calls[0]["id"].startswith("call_")
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris", "unit": "celsius"}


def test_tool_results_round_trip_through_the_template(tool_server) -> None:
    client, scripted = tool_server
    scripted.script = "It is 22 °C and sunny in Paris."
    history = [
        *ASK,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "22 C, sunny"},
    ]
    choice = client.chat.completions.create(model="tiny", messages=history, tools=WEATHER).choices[
        0
    ]
    assert choice.finish_reason == "stop"
    assert choice.message.content == "It is 22 °C and sunny in Paris."
    assert not choice.message.tool_calls
    prompt = scripted.prompt()
    assert '"arguments": {"city": "Paris"}' in prompt  # a mapping, not a JSON string in a string
    assert "22 C, sunny" in prompt


@pytest.mark.parametrize("stream", [False, True])
def test_parallel_tool_calls_can_be_switched_off(tool_server, stream) -> None:
    client, scripted = tool_server
    scripted.script = CALL + "\n" + CALL.replace("Paris", "Rome")

    def cities(**extra) -> list[str]:
        kw = dict(model="tiny", messages=ASK, tools=WEATHER, **extra)
        if stream:
            deltas = [c.choices[0].delta for c in client.chat.completions.create(stream=True, **kw)]
            calls = [tc for d in deltas for tc in d.tool_calls or []]
        else:
            calls = client.chat.completions.create(**kw).choices[0].message.tool_calls
        return [json.loads(c.function.arguments)["city"] for c in calls]

    assert cities() == ["Paris", "Rome"]
    assert cities(parallel_tool_calls=False) == ["Paris"]


def test_chat_template_kwargs_reach_the_template(tool_server, monkeypatch) -> None:
    client, scripted = tool_server
    scripted.script = "ok"
    monkeypatch.setattr(
        scripted.engine.tokenizer, "chat_template", "{{ 'think' if enable_thinking else 'answer' }}"
    )
    for value, expected in ((True, "think"), (False, "answer")):
        client.chat.completions.create(
            model="tiny",
            messages=ASK,
            extra_body={"chat_template_kwargs": {"enable_thinking": value}},
        )
        assert scripted.prompt() == expected
    for bad in ([], {"messages": []}):
        with pytest.raises(openai.BadRequestError):
            client.chat.completions.create(
                model="tiny", messages=ASK, extra_body={"chat_template_kwargs": bad}
            )


def test_without_tools_the_text_is_returned_verbatim(tool_server) -> None:
    client, scripted = tool_server
    scripted.script = SCRIPT
    for extra in ({}, {"tools": WEATHER, "tool_choice": "none"}):
        choice = client.chat.completions.create(model="tiny", messages=ASK, **extra).choices[0]
        assert choice.message.content == SCRIPT
        assert choice.finish_reason == "stop"
        assert not choice.message.tool_calls
        assert "<tools>" not in scripted.prompt()


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": WEATHER, "tool_choice": "required"},
        {"tools": WEATHER, "tool_choice": {"type": "function", "function": {"name": "x"}}},
        {"tools": [{"type": "function"}]},
    ],
)
def test_unsupported_tool_requests_are_rejected(tool_server, extra) -> None:
    client, _ = tool_server
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="tiny", messages=ASK, **extra)


# -- Hub repo ids --------------------------------------------------------------


def test_repo_ids() -> None:
    assert is_repo_id("Qwen/Qwen2.5-0.5B-Instruct")
    assert is_repo_id("HuggingFaceTB/SmolLM2-135M-Instruct")
    for name in ("model", "a/b/c", "../x", "x/..", "C:\\models\\x", "/abs/path", ""):
        assert not is_repo_id(name), name


def test_local_directories_are_used_as_they_are(tmp_path) -> None:
    assert resolve_model(tmp_path) == tmp_path
    with pytest.raises(FileNotFoundError, match="neither a checkpoint directory"):
        resolve_model(tmp_path / "missing" / "model")


def test_repo_ids_go_through_the_hub_cache(monkeypatch, tmp_path) -> None:
    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls = []

    def fake_snapshot_download(repo_id, revision=None, allow_patterns=None):
        calls.append((repo_id, revision, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert resolve_model("org/model", "v1.0") == tmp_path
    assert calls == [("org/model", "v1.0", ALLOW_PATTERNS)]

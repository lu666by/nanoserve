"""The OpenAI-compatible server, exercised with the official ``openai`` client."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.request

import pytest
from aiohttp import web

from nanoserve import EngineConfig, LLMEngine
from nanoserve.server import create_app

openai = pytest.importorskip("openai")


@pytest.fixture(scope="module")
def server(qwen2):
    engine = LLMEngine.from_pretrained(
        qwen2[0], EngineConfig(block_size=4, num_blocks=256, max_model_len=200)
    )
    app, _ = create_app(engine, "tiny-qwen2")
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app, handler_cancellation=True)
    ready = threading.Event()
    port: list[int] = []

    def run() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        port.append(site._server.sockets[0].getsockname()[1])  # type: ignore[union-attr]
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert ready.wait(30)
    base = f"http://127.0.0.1:{port[0]}"
    yield base, engine
    asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(30)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(30)


@pytest.fixture(scope="module")
def client(server):
    return openai.OpenAI(base_url=server[0] + "/v1", api_key="unused", max_retries=0)


def test_models_and_health(server, client):
    assert [m.id for m in client.models.list().data] == ["tiny-qwen2"]
    with urllib.request.urlopen(server[0] + "/health") as r:
        assert json.load(r) == {"status": "ok"}


def test_completion_is_seeded_and_reports_usage(client):
    kw = dict(
        model="tiny-qwen2",
        prompt="Paged attention",
        max_tokens=12,
        seed=42,
        temperature=0.9,
        extra_body={"ignore_eos": True},
    )
    a = client.completions.create(**kw)
    b = client.completions.create(**kw)
    assert a.choices[0].text == b.choices[0].text
    assert a.choices[0].finish_reason == "length"
    assert a.usage.completion_tokens == 12
    assert a.usage.total_tokens == a.usage.prompt_tokens + 12


def test_streamed_completion_matches_non_streamed(client):
    kw = dict(
        model="tiny-qwen2",
        prompt="Continuous batching",
        max_tokens=20,
        seed=7,
        extra_body={"ignore_eos": True},
    )
    whole = client.completions.create(**kw).choices[0].text
    chunks = list(client.completions.create(stream=True, **kw))
    assert "".join(c.choices[0].text for c in chunks) == whole
    assert chunks[-1].choices[0].finish_reason == "length"


def test_chat_stream_and_n(client):
    messages = [{"role": "user", "content": "Say something."}]
    reply = client.chat.completions.create(
        model="tiny-qwen2",
        messages=messages,
        max_tokens=10,
        n=3,
        seed=1,
        extra_body={"ignore_eos": True},
    )
    assert [c.index for c in reply.choices] == [0, 1, 2]
    assert len({c.message.content for c in reply.choices}) > 1  # different seeds per choice
    stream = client.chat.completions.create(
        model="tiny-qwen2",
        messages=messages,
        max_tokens=10,
        seed=1,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"ignore_eos": True},
    )
    chunks = list(stream)
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == reply.choices[0].message.content  # choice 0 uses the request's seed
    assert chunks[-1].usage.completion_tokens == 10


def test_prefix_cache_shows_in_usage(client):
    prompt = "The quick brown fox jumps over the lazy dog. " * 3
    client.completions.create(model="tiny-qwen2", prompt=prompt, max_tokens=2)
    again = client.completions.create(model="tiny-qwen2", prompt=prompt, max_tokens=2)
    assert again.usage.prompt_tokens_details.cached_tokens > 0


def test_stop_strings(client):
    kw = dict(
        model="tiny-qwen2", prompt="Hello", max_tokens=30, seed=3, extra_body={"ignore_eos": True}
    )
    full = client.completions.create(**kw).choices[0].text
    stop = full[6:8]
    cut = client.completions.create(stop=[stop], **kw).choices[0]
    assert cut.text == full[: full.index(stop)]
    assert cut.finish_reason == "stop"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"model": "gpt-4", "prompt": "x"}, "not served here"),
        ({"prompt": "x", "max_tokens": 0}, "max_tokens"),
        ({"prompt": "x", "presence_penalty": 0.5}, "not supported"),
        ({"prompt": "x", "temperature": "hot"}, "temperature"),
        ({"prompt": [1, 2, 99999]}, "outside the vocabulary"),
        ({"prompt": "word " * 300}, "maximum context length"),
    ],
)
def test_bad_requests(server, body, message):
    req = urllib.request.Request(
        server[0] + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(req)
    assert info.value.code == 400
    assert message in json.load(info.value)["error"]["message"]


def test_client_disconnect_aborts_the_request(server, client):
    _, engine = server
    stream = client.completions.create(
        model="tiny-qwen2",
        prompt="abort me",
        max_tokens=150,
        stream=True,
        extra_body={"ignore_eos": True},
    )
    for i, _ in enumerate(stream):
        if i == 2:
            break
    stream.close()
    deadline = time.time() + 20
    while engine.has_unfinished_requests() and time.time() < deadline:
        time.sleep(0.05)
    assert not engine.has_unfinished_requests()
    assert engine.kv.usage == 0


def test_metrics(server, client):
    client.completions.create(model="tiny-qwen2", prompt="metrics", max_tokens=3)
    with urllib.request.urlopen(server[0] + "/metrics") as r:
        text = r.read().decode()
    assert "nanoserve_generation_tokens_total" in text
    assert 'nanoserve_time_to_first_token_seconds_bucket{le="+Inf"}' in text
    count = next(
        line
        for line in text.splitlines()
        if line.startswith("nanoserve_e2e_request_latency_seconds_count")
    )
    assert int(count.split()[-1]) > 0

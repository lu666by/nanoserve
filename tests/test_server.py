"""The OpenAI-compatible server, exercised with the official ``openai`` client."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from nanoserve import EngineConfig, LLMEngine, SamplingParams
from nanoserve.server import AsyncEngine, create_app
from nanoserve.trace import to_html

from .conftest import running

openai = pytest.importorskip("openai")


@pytest.fixture(scope="module")
def server(qwen2):
    engine = LLMEngine.from_pretrained(
        qwen2[0], EngineConfig(block_size=4, num_blocks=256, max_model_len=200)
    )
    with running(create_app(engine, "tiny-qwen2")[0]) as base:
        yield base, engine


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
        ({"prompt": "x", "stream": True, "stream_options": True}, "stream_options"),
        ({"prompt": "x", "stop_token_ids": [1, "bad"]}, "stop_token_ids"),
        ({"prompt": "x", "stop_token_ids": [True]}, "stop_token_ids"),
        ({"prompt": "x", "best_of": 2}, "best_of"),
        ({"prompt": [1, 2, 99999]}, "outside the vocabulary"),
        ({"prompt": "word " * 300}, "maximum context length"),
        ({"prompt": [1, True]}, "invalid prompt"),
        ({"prompt": "\ud83d"}, "not valid Unicode"),  # half an emoji
        ({"prompt": "x", "seed": 10**30}, "seed"),
        ({"prompt": "x", "temperature": float("nan")}, "temperature"),
        ({"prompt": "x", "temperature": 10**400}, "too large"),
        ({"prompt": "x", "response_format": {"type": "json_object"}}, "response_format"),
        ({"prompt": "x", "guided_choice": ["a", "b"]}, "guided_choice"),
        ({"prompt": "x", "repetition_penalty": 1.2}, "repetition_penalty"),
        ({"prompt": "x", "tools": [{}]}, "tools"),
        pytest.param("[" * 100_000, "not valid JSON", id="nested too deeply"),
    ],
)
def test_bad_requests(server, body, message):
    req = urllib.request.Request(
        server[0] + "/v1/completions",
        data=(body if isinstance(body, str) else json.dumps(body)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(req)
    assert info.value.code == 400
    assert message in json.load(info.value)["error"]["message"]


def test_settings_that_change_nothing_are_accepted(client):
    neutral = {
        "repetition_penalty": 1.0,
        "response_format": {"type": "text"},
        "logit_bias": {},
        "min_tokens": 0,
    }
    reply = client.completions.create(
        model="tiny-qwen2",
        prompt="Hello",
        max_tokens=2,
        presence_penalty=0,
        frequency_penalty=0.0,
        extra_body=neutral,
    )
    assert reply.usage.completion_tokens > 0


def test_the_largest_seed_works_for_every_choice(client):
    kw = dict(model="tiny-qwen2", prompt="Hello", max_tokens=8, n=3, seed=2**63 - 1)
    first, again = (client.completions.create(**kw) for _ in range(2))
    assert [c.text for c in first.choices] == [c.text for c in again.choices]
    assert len({c.text for c in first.choices}) > 1


# -- the engine thread -----------------------------------------------------------


@pytest.fixture
def small_engine(qwen2):
    return LLMEngine.from_pretrained(qwen2[0], EngineConfig(block_size=4, num_blocks=64))


def test_a_request_cancelled_before_it_starts_never_runs(small_engine):
    async_engine = AsyncEngine(small_engine)

    async def scenario():
        long = SamplingParams(max_tokens=100, ignore_eos=True)
        cancelled = asyncio.ensure_future(anext(async_engine.generate([5, 6], long, "a")))
        await asyncio.sleep(0)  # it is in the inbox, and the engine has not looked yet
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        async_engine.start()
        short = SamplingParams(max_tokens=3, ignore_eos=True)
        return [out async for out in async_engine.generate([7, 8], short, "b")]

    outs = asyncio.run(asyncio.wait_for(scenario(), 30))
    async_engine.shutdown()
    assert outs[-1].finished and len(outs[-1].token_ids) == 3
    assert small_engine.stats.generation_tokens == 3


def test_waiting_for_the_step_that_is_running_counts(small_engine, monkeypatch):
    """The engine takes new requests in between two steps, but they arrived when they arrived."""
    async_engine = AsyncEngine(small_engine)
    real, entered, go_on = small_engine.runner.execute, threading.Event(), threading.Event()

    def slow(sched):
        entered.set()
        go_on.wait(20)
        return real(sched)

    monkeypatch.setattr(small_engine.runner, "execute", slow)

    async def scenario():
        async_engine.start()
        one = SamplingParams(max_tokens=1, ignore_eos=True)
        first = asyncio.ensure_future(anext(async_engine.generate([5, 6], one, "a")))
        await asyncio.to_thread(entered.wait, 20)
        second = asyncio.ensure_future(anext(async_engine.generate([7, 8], one, "b")))
        await asyncio.sleep(0.3)
        go_on.set()
        await first
        return (await second).metrics

    times = asyncio.run(asyncio.wait_for(scenario(), 30))
    async_engine.shutdown()
    assert times["first_token_time"] - times["arrival_time"] > 0.25


def test_a_failed_step_fails_its_requests_and_nothing_else(small_engine, monkeypatch):
    real = small_engine.runner.execute
    failures = iter([True])

    def once(sched):
        if next(failures, False):
            raise RuntimeError("out of memory")
        return real(sched)

    monkeypatch.setattr(small_engine.runner, "execute", once)
    with running(create_app(small_engine, "tiny")[0]) as base:
        client = openai.OpenAI(base_url=base + "/v1", api_key="-", max_retries=0)
        kw = dict(model="tiny", prompt="The quick brown fox jumps", max_tokens=5, temperature=0)
        with pytest.raises(openai.InternalServerError, match="out of memory"):
            client.completions.create(**kw)
        text = client.completions.create(**kw).choices[0].text
    fresh = LLMEngine(small_engine.model, small_engine.config, tokenizer=small_engine.tokenizer)
    fresh.add_request(kw["prompt"], SamplingParams(max_tokens=5, temperature=0))
    outs = []
    while fresh.has_unfinished_requests():
        outs += fresh.step()
    assert text == outs[-1].text  # not computed from the K/V of the step that failed


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_dead_engine_is_reported_instead_of_hanging(small_engine, monkeypatch):
    def bug():
        raise AssertionError("a bug in the engine")

    with running(create_app(small_engine, "tiny")[0]) as base:
        client = openai.OpenAI(base_url=base + "/v1", api_key="-", max_retries=0, timeout=20)
        monkeypatch.setattr(small_engine, "has_unfinished_requests", bug)
        for _ in range(2):  # the request that meets the bug, and one that comes later
            with pytest.raises(openai.InternalServerError, match="a bug in the engine"):
                client.completions.create(model="tiny", prompt="Hello", max_tokens=5)
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(base + "/health")
    assert info.value.code == 503


def test_best_of_one_with_n_one_is_accepted(client):
    reply = client.completions.create(
        model="tiny-qwen2", prompt="Hello", max_tokens=2, n=1, best_of=1
    )
    assert len(reply.choices) == 1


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


def test_trace(server, small_engine):
    def get(url):
        with urllib.request.urlopen(url) as r:
            return r.headers["Content-Type"], r.read().decode()

    for path in ("/trace", "/trace.json"):  # nobody asked for a recording
        with pytest.raises(urllib.error.HTTPError) as info:
            get(server[0] + path)
        assert info.value.code == 404

    small_engine.record(title="tiny")
    with running(create_app(small_engine, "tiny")[0]) as base:
        assert json.loads(get(base + "/trace.json")[1])["steps"] == []
        client = openai.OpenAI(base_url=base + "/v1", api_key="-", max_retries=0)
        client.completions.create(model="tiny", prompt="Hello", max_tokens=5)
        kind, text = get(base + "/trace.json")
        trace = json.loads(text)
        assert kind == "application/json; charset=utf-8"
        assert trace["title"] == "tiny" and trace["requests"][0]["output"] == 5
        assert get(base + "/trace") == ("text/html; charset=utf-8", to_html(trace))

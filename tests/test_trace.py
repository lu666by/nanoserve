"""The flight recorder: a trace says what the engine did, all of it, and never what was written."""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from nanoserve import EngineConfig, LLMEngine, Recorder, SamplingParams, demo
from nanoserve.__main__ import main
from nanoserve.trace import WORK_DEFAULTS, BlockMap, load_trace, to_html, to_json, trace_path


@pytest.fixture(scope="module")
def models():
    return demo.models()


def make_engine(models, **settings) -> LLMEngine:
    settings = {"block_size": 8, "num_blocks": 40, "num_speculative_tokens": 0, **settings}
    return LLMEngine(models[0], EngineConfig(**settings), draft_model=models[1])


def prompt(length: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(3, 512) for _ in range(length)]


def tokens(n: int, **kwargs) -> SamplingParams:
    return SamplingParams(max_tokens=n, seed=1, ignore_eos=True, **kwargs)


def work(step: dict) -> list[tuple]:
    """The work entries of a step with every field present."""
    return [(*entry, *WORK_DEFAULTS[len(entry) - 2 :]) for entry in step.get("work", ())]


def run(engine: LLMEngine) -> None:
    while engine.has_unfinished_requests():
        engine.step()


# -- random runs, compared with the engine at every step -------------------------


def cache_of(engine: LLMEngine) -> dict:
    """Which blocks are cached and which request uses which, read off the block pool."""
    pool, table = engine.kv.pool.blocks, engine.kv.block_table
    return {
        "cached": [b.block_id for b in pool if not b.ref_count and b.block_hash is not None],
        "tables": {i: table(i) for i in engine.requests if table(i)},
    }


def reading(sched) -> int:
    """Tokens of prompts, or of requests computed again: all but the one that decoding takes."""
    own = [(s.request, s.num_new_tokens - s.num_spec_tokens) for s in sched.scheduled]
    return sum(n for r, n in own if n > 1 or r.num_computed_tokens < r.num_prompt_tokens)


def random_run(models, seed: int) -> SimpleNamespace:
    """Requests that come, go, are cancelled and fail, while somebody writes down the truth."""
    rng = random.Random(seed)
    engine = make_engine(
        models,
        num_blocks=rng.choice([24, 40]),
        max_num_seqs=rng.choice([3, 8]),
        max_num_batched_tokens=rng.choice([24, 48]),
        num_speculative_tokens=rng.choice([0, 1, 3]),
        enable_prefix_caching=seed % 4 != 3,
    )
    shared = [prompt(30, seed=1), prompt(17, seed=2)]
    names = iter(f"r{i}" for i in range(1000))

    def add() -> None:
        own = [rng.randrange(3, 512) for _ in range(rng.randrange(1, 40))]
        engine.add_request(
            rng.choice([[], *shared]) + own, tokens(rng.randrange(1, 30)), next(names)
        )

    for _ in range(3):
        add()
        engine.step()  # the recording starts in the middle of a run
    before = (engine.stats.generation_tokens, engine.stats.spec_accepted, engine.kv.stats.hits,
              engine.kv.stats.evictions, engine.scheduler.num_preemptions)  # fmt: skip
    recorder = engine.record(max_steps=25 if seed % 3 == 2 else 4000)

    during, after = [], []
    execute, failing = engine.runner.execute, [False]

    def watched(sched):
        batch = [
            [r.request_id for r in q] for q in (engine.scheduler.waiting, engine.scheduler.running)
        ]
        during.append(
            {**cache_of(engine), "waiting": batch[0], "running": batch[1], "prompt": reading(sched)}
        )
        if failing[0]:
            raise RuntimeError("out of memory")
        return execute(sched)

    engine.runner.execute = watched
    failures, spoke = 0, []
    for i in range(80):
        if rng.random() < 0.35:
            add()
        if rng.random() < 0.05 and engine.requests:
            engine.abort_request(rng.choice(list(engine.requests)))
            if after:
                after[-1] = cache_of(engine)
        failing[0] = i in (30, 31, 55) and seed % 2 == 0
        steps, outputs = len(during), []
        try:
            outputs = engine.step()
        except RuntimeError:
            failures += 1
        if len(during) > steps:  # there was something to do
            after.append(cache_of(engine))
            spoke.append({o.request_id for o in outputs if o.new_token_ids})
    trace = json.loads(to_json(recorder.snapshot()))
    first = trace["dropped"]
    return SimpleNamespace(
        engine=engine, trace=trace, before=before, failures=failures, during=during[first:],
        after=after[first:], spoke=spoke[first:], ids={r["n"]: r["id"] for r in trace["requests"]},
    )  # fmt: skip


@pytest.fixture(scope="module", params=range(8))
def recorded(request, models):
    return random_run(models, request.param)


def test_a_replay_shows_the_cache_as_it_was(recorded):
    trace, ids = recorded.trace, recorded.ids
    blocks = BlockMap(**trace["before"])

    def replayed() -> dict:
        tables = {ids[n]: table for n, table in blocks.tables.items()}
        return {"cached": sorted(blocks.cached), "tables": tables}

    assert len(trace["steps"]) == len(recorded.during) > 20
    for step, during, after in zip(trace["steps"], recorded.during, recorded.after, strict=True):
        blocks.start(step)
        assert replayed() == {key: during[key] for key in ("cached", "tables")}
        assert (step["run"], step.get("wait", 0)) == (
            len(during["running"]),
            len(during["waiting"]),
        )
        blocks.end(step)
        assert replayed() == after


def test_a_trace_adds_up_to_the_counters_of_the_engine(recorded):
    trace, engine = recorded.trace, recorded.engine
    if trace["dropped"]:
        pytest.skip("the first steps are gone")
    done = [entry for step in trace["steps"] for entry in work(step)]
    hits = sum(
        entry[1]
        for step in trace["steps"]
        for entry in work(step)
        if entry[0] in step.get("admitted", ())
    )
    count = {
        key: sum(len(s.get(key, ())) for s in trace["steps"]) for key in ("evicted", "preempted")
    }
    interrupted = sum(step["run"] for step in trace["steps"] if "error" in step)
    now = (engine.stats.generation_tokens, engine.stats.spec_accepted, engine.kv.stats.hits,
           engine.kv.stats.evictions, engine.scheduler.num_preemptions)  # fmt: skip
    told = (sum(e[3] for e in done), sum(e[5] for e in done), hits, count["evicted"],
            count["preempted"] + interrupted)  # fmt: skip
    assert told == tuple(b - a for a, b in zip(recorded.before, now, strict=True))
    assert sum("error" in step for step in trace["steps"]) == recorded.failures


NODE = shutil.which("node")
REPLAY = """
const [page, trace] = process.argv.slice(1).map((f) => require("fs").readFileSync(f, "utf8"));
const script = page.match(/<script id="replay">([^]*?)<\\/script>/)[1];
const { replay, describe, figures, mostEventful, WORDS } =
  new Function(script + "; return { replay, describe, figures, mostEventful, WORDS };")();
const run = replay(JSON.parse(trace)), id = (n) => run.requests.find((r) => r.n === n).id;
const text = (parts) => [parts].flat().map((p) => String(p?.id ?? p)).join("");
const sums = figures(run);
console.log(JSON.stringify({
  figures: { ...sums, pause: sums.pause && [sums.pause.r.id, sums.pause.time, sums.pause.step.i] },
  pauses: Object.fromEntries(run.requests.map((r) => [r.id, r.pause?.time])),
  opensAt: mostEventful(run),
  steps: run.steps.map((s, i) => {
    const map = run.blocksAt(i);
    return {
      cached: [...map.cached].sort((a, b) => a - b),
      tables: Object.fromEntries([...map.tables].map(([n, blocks]) => [id(n), blocks])),
      waiting: run.queueAt(i).map((r) => r.id).sort(),
      running: [...s.work.map((w) => w.r.id), ...s.idle.map((r) => r.id)].sort(),
      counts: s.counts, sum: s.sum, tip: WORDS.en.tip.load(s).map(text),
      en: [WORDS.en.lead(s, run.engine), ...describe(run, i, WORDS.en).map((d) => d.text)]
        .map(text),
      zh: [WORDS.zh.lead(s, run.engine), ...describe(run, i, WORDS.zh).map((d) => d.text)]
        .map(text),
    };
  }),
}));
"""


def replay_in_the_page(trace: dict, folder) -> dict:
    """What the script of the page makes of a trace."""
    page, data = folder / "page.html", folder / "trace.json"
    page.write_text(to_html(trace), encoding="utf-8")
    data.write_text(to_json(trace), encoding="utf-8")
    argv = [NODE, "-e", REPLAY, str(page), str(data)]
    done = subprocess.run(argv, capture_output=True, encoding="utf-8", check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_page_replays_the_same(recorded, tmp_path):
    page = replay_in_the_page(recorded.trace, tmp_path)
    steps = zip(page["steps"], recorded.during, recorded.trace["steps"], strict=True)
    for shown, during, step in steps:
        for key in ("cached", "tables"):
            assert shown[key] == during[key]
        for key in ("waiting", "running"):
            assert shown[key] == sorted(during[key])
        users = [b for table in during["tables"].values() for b in table]
        assert shown["counts"]["used"] == len(set(users))
        assert shown["counts"]["shared"] == len({b for b in users if users.count(b) > 1})
        entries = work(step)
        total, accepted = (sum(e[field] for e in entries) for field in (2, 5))
        wasted = sum(e[4] for e in entries) - accepted
        if "error" in step:
            sums = {"prompt": 0, "kept": 0, "wasted": 0, "lost": total}
        else:
            kept = total - during["prompt"] - wasted
            sums = {"prompt": during["prompt"], "kept": kept, "wasted": wasted, "lost": 0}
        assert shown["sum"] == {**sums, "all": total}
        assert shown["tip"][0].startswith(f"{total} token") and len(shown["tip"]) == 2
        for sentence in (*shown["en"], *shown["zh"]):
            assert not re.search("undefined|null|NaN|object", sentence), sentence
        assert len(shown["en"]) == len(shown["zh"]) > 1

    pauses, spoken = {}, {}
    for spoke, step in zip(recorded.spoke, recorded.trace["steps"], strict=True):
        for name in spoke:
            now = step["t"] + step["dt"]
            if name in spoken:
                pauses[name] = max(pauses.get(name, 0), now - spoken[name])
            spoken[name] = now
    assert page["pauses"] == pytest.approx(pauses)
    name, longest, _ = page["figures"]["pause"]
    assert pauses[name] == pytest.approx(longest) == max(pauses.values())


# -- what a step says ------------------------------------------------------------


def scarce_run(models, young: int = 14, late_by: int = 0, **settings) -> dict:
    """Three requests that get in each other's way: 8 blocks are 64 tokens."""
    engine = make_engine(models, num_blocks=8, **settings)
    engine.add_request(prompt(20, seed=1), tokens(20, temperature=0), "old")
    engine.add_request(prompt(young, seed=2), tokens(30, temperature=0), "young")
    engine.add_request(prompt(9, seed=3), tokens(2, temperature=0), "late")
    for _ in range(late_by):
        engine.step()
    recorder = engine.record()
    run(engine)
    return recorder.snapshot()


def test_a_step_names_its_reasons(models):
    trace = scarce_run(models, max_num_seqs=2, max_num_batched_tokens=24)
    steps = trace["steps"]
    assert [r["id"] for r in trace["requests"]] == ["old", "young", "late"]
    # "young" gets the 4 tokens that "old" leaves of the budget, and "late" none.
    assert work(steps[0]) == [(0, 0, 20, 1, 0, 0, None), (1, 0, 4, 0, 0, 0, "budget")]
    assert (steps[0]["admitted"], steps[0]["held"]) == ([0, 1], [2, "budget"])
    assert work(steps[1]) == [(0, 20, 1, 1, 0, 0, None), (1, 4, 10, 1, 0, 0, None)]
    assert steps[1]["held"] == [2, "seqs"]
    # "old" and "young" would need 40 and 44 tokens of the 64.
    preempting = next(step for step in steps if "preempted" in step)
    assert preempting["preempted"][0][:2] == [1, 0]
    assert preempting["held"] == [1, "preemption"]
    later = steps[steps.index(preempting) + 1]
    assert later["held"] == [1, "blocks"]
    back = next(s for s in steps[steps.index(later) :] if 1 in s.get("admitted", ()))
    (again,) = [w for w in work(back) if w[0] == 1]
    assert again[1] > 0  # part of it was still in the prefix cache
    rows = trace["requests"]
    assert [r["reason"] for r in rows] == ["length"] * 3 and [r["output"] for r in rows] == [
        20,
        30,
        2,
    ]
    assert rows[1]["preempted"] >= 1 and "preempted" not in rows[0]


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_page_says_what_happened(models, tmp_path):
    trace = scarce_run(models, max_num_seqs=2, max_num_batched_tokens=24)
    said = [step["en"] for step in replay_in_the_page(trace, tmp_path)["steps"]]
    one, waits = "1 request got its next token.", "young and late wait in the queue. young is next"
    assert said[0] == [
        "24 tokens computed for 2 requests, out of a budget of 24.",
        "old joined the batch and computed its 20 prompt tokens. It got its first token.",
        "young joined the batch and computed the first 4 of its 14 prompt tokens. "
        "The budget had no room for more.",
        "late waits in the queue. late is next, but the budget was used up.",
    ]
    assert said[1] == [
        "11 tokens computed for 2 requests, out of a budget of 24.",
        "young computed tokens 5 to 14 of 14. It got its first token.",
        one,
        "late waits in the queue. late is next, but the batch is full (2 requests).",
    ]
    (preempting,) = (i for i, step in enumerate(trace["steps"]) if "preempted" in step)
    assert said[preempting][1:] == [
        "old needed KV blocks and there were not enough free ones, so young, the last to join, "
        "was preempted: it gave up its blocks and waits at the front of the queue.",
        one,
        f"{waits}, but nobody joins in a step that had to preempt.",
    ]
    finishing = trace["steps"].index(next(s for s in trace["steps"] if "done" in s))
    assert said[finishing][1:] == [
        one,
        "old finished after 20 tokens, its length limit.",
        f"{waits}, but there were not enough free KV blocks for it.",
    ]
    # Of its 26 tokens, 25 had been computed before, and 24 are three full blocks.
    assert said[finishing + 1][1:] == [
        "young is back in the batch with 24 of its 26 tokens still in the cache and computed "
        "the other 2, 1 of them again. It goes on generating.",
        "late joined the batch and computed its 9 prompt tokens. It got its first token.",
        "2 cached blocks were overwritten: their prefixes can no longer be reused.",
    ]
    assert said[-1][1:] == [one, "young finished after 30 tokens, its length limit."]


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_page_says_why_there_were_fewer_drafts(models, tmp_path):
    # The model is its own draft model, so every draft is accepted.
    settings = {"max_num_batched_tokens": 16, "num_speculative_tokens": 3}
    trace = scarce_run((models[0], models[0]), **settings)
    said = [step["en"][1:] for step in replay_in_the_page(trace, tmp_path)["steps"]]
    assert said[2] == [
        "young computed tokens 13 to 14 of 14. It got its first token.",
        "late joined the batch and computed its 9 prompt tokens. It got its first token.",
        "1 request was generating. The model checked 3 draft tokens and accepted 3, "
        "which makes 4 new tokens in one step.",
    ]
    assert said[3] == [
        "3 requests were generating. The model checked 3 draft tokens and accepted 3, "
        "which makes 6 new tokens in one step.",
        "young got no draft tokens: there were no free KV blocks for them.",
        "late got fewer draft tokens: it is close to the length limit.",
        "late finished after 2 tokens, its length limit.",
    ]


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_page_counts_the_last_token_of_a_prompt(models, tmp_path):
    # The budget leaves one token of the prompt for the second step, which fails at first.
    engine = make_engine(
        (models[0], models[0]), max_num_batched_tokens=16, num_speculative_tokens=3
    )
    recorder, execute = engine.record(), engine.runner.execute
    engine.add_request(prompt(17), tokens(9, temperature=0), "a")
    engine.step()
    engine.runner.execute = lambda sched: 1 / 0
    with pytest.raises(ZeroDivisionError):
        engine.step()
    engine.runner.execute = execute
    run(engine)
    said = [step["en"] for step in replay_in_the_page(recorder.snapshot(), tmp_path)["steps"]]
    assert said[0][1:] == [
        "a joined the batch and computed the first 16 of its 17 prompt tokens. "
        "The budget had no room for more."
    ]
    assert said[1] == [
        "This step failed (ZeroDivisionError) and its work is lost. "
        "The engine empties the KV cache and computes every running request again.",
        "a was in the batch.",
    ]
    assert said[2][1:] == [
        "a is back in the batch and computed the first 16 of its 17 tokens, all of them again. "
        "The budget had no room for more."
    ]
    assert said[3] == [
        "4 tokens computed for 1 request, out of a budget of 16.",
        "a computed token 17 of 17. It got its first token, and the model accepted "
        "3 of 3 draft tokens after it.",
    ]


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_longest_pause_leads_to_its_reason(models, tmp_path):
    trace = scarce_run(models, max_num_seqs=2, max_num_batched_tokens=24)
    steps = trace["steps"]
    for i, step in enumerate(steps):
        step["t"], step["dt"] = float(i), 1.0
    (preempting,) = (i for i, step in enumerate(steps) if "preempted" in step)
    back = next(
        i for i, step in enumerate(steps) if i > preempting and 1 in step.get("admitted", ())
    )
    figures = replay_in_the_page(trace, tmp_path)["figures"]
    assert figures["pause"] == ["young", back - preempting + 1, preempting]
    # Nobody else had to wait longer than a step, until one of them takes very long.
    for step in steps[5:]:
        step["t"] += 99
    steps[4]["dt"] = 100.0
    figures = replay_in_the_page(trace, tmp_path)["figures"]
    assert figures["pause"] == ["old", 100, 4]


@pytest.mark.skipif(not NODE, reason="needs node")
@pytest.mark.parametrize("late_by", [0, 15])  # 15: the recording starts after the preemption
def test_a_request_that_comes_back_with_nothing_to_repeat(models, tmp_path, late_by):
    # It has 25 tokens when it is preempted: three full blocks, and one that is new.
    settings = {"max_num_seqs": 2, "max_num_batched_tokens": 24}
    trace = scarce_run(models, young=13, late_by=late_by, **settings)
    said = [text for step in replay_in_the_page(trace, tmp_path)["steps"] for text in step["en"]]
    assert [text for text in said if text.startswith("young is back")] == [
        "young is back in the batch with 24 of its 25 tokens still in the cache and computed "
        "the other 1. It goes on generating."
    ]


def test_cancelled_requests(models):
    engine = make_engine(models, max_num_seqs=1)
    recorder = engine.record()
    engine.add_request(prompt(5), tokens(9), "never seen by a step")
    engine.abort_request("never seen by a step")
    engine.add_request(prompt(12), tokens(9), "running")
    engine.add_request(prompt(12), tokens(9), "waiting")
    engine.step()
    engine.abort_request("running")
    engine.abort_request("waiting")
    trace = recorder.snapshot()
    assert [(r["id"], r["reason"]) for r in trace["requests"]] == [
        ("running", "abort"),
        ("waiting", "abort"),
    ]
    (step,) = trace["steps"]
    assert [n for n, *_ in step["done"]] == [r["n"] for r in trace["requests"]]
    blocks = BlockMap()
    blocks.start(step)
    blocks.end(step)
    assert not blocks.tables and len(blocks.cached) == 1  # the one full block of 12 tokens


def test_a_long_recording_forgets_the_oldest_steps(models):
    engine = make_engine(models)
    recorder = engine.record(max_steps=10)
    for i in range(6):
        engine.add_request(prompt(20, seed=i), tokens(5), f"r{i}")
        run(engine)
    trace = recorder.snapshot()
    assert (len(trace["steps"]), trace["dropped"]) == (10, 20)
    assert [r["id"] for r in trace["requests"]] == ["r4", "r5"]
    with pytest.raises(ValueError, match="max_steps"):
        engine.record(max_steps=0)


def test_recording_changes_nothing(models):
    def serve(record: bool) -> list[list[int]]:
        engine = make_engine(
            models, num_blocks=20, max_num_batched_tokens=32, num_speculative_tokens=3
        )
        if record:
            assert isinstance(engine.record(), Recorder)
        for i in range(6):
            engine.add_request(prompt(10 + 5 * i, seed=i), tokens(25), f"r{i}")
        requests = list(engine.requests.values())
        run(engine)
        assert engine.scheduler.num_preemptions > 0
        return [r.output_token_ids for r in requests]

    assert serve(record=True) == serve(record=False)


# -- privacy and files -----------------------------------------------------------


def test_what_was_written_stays_out(qwen2):
    engine = LLMEngine.from_pretrained(qwen2[0], EngineConfig(block_size=4, num_blocks=64))
    recorder = engine.record()
    engine.add_request("the launch code is brown fox", tokens(6))
    engine.step()

    def fail(_):
        raise RuntimeError("could not compute 'the launch code is brown fox'")

    execute, engine.runner.execute = engine.runner.execute, fail
    with pytest.raises(RuntimeError, match="launch code"):
        engine.step()
    engine.runner.execute = execute
    run(engine)
    trace = recorder.snapshot()
    assert trace["steps"][1]["error"] == "RuntimeError"
    for text in (to_json(trace), to_html(trace)):
        assert not re.search("launch|brown fox|could not", text)


def test_the_page_loads_nothing_and_no_name_can_break_out_of_the_data(models):
    engine = make_engine(models)
    recorder = engine.record(title="</script><script>alert(1)</script>{{TRACE}}")
    engine.add_request(prompt(5), tokens(2), "<!--<script>\u2028名前")
    run(engine)
    page, empty = to_html(recorder.snapshot()), to_html(make_engine(models).record().snapshot())
    assert page.count("<script") == empty.count("<script")
    assert page.count("</script") == empty.count("</script")
    data = re.search(r'<script id="trace"[^>]*>(.*?)</script>', page, re.DOTALL)
    assert json.loads(data[1]) == json.loads(to_json(recorder.snapshot()))
    assert "default-src 'none'" in page
    assert not re.search(r"(https?:)?//[\w.]+\.\w+/|\bfetch\(|import\(|XMLHttpRequest", page)


def test_files(models, tmp_path, capsys):
    engine = make_engine(models)
    recorder = engine.record(title="a test")
    engine.add_request(prompt(5), tokens(3))
    run(engine)
    path = recorder.save(tmp_path / "run.JSON")
    assert load_trace(path) == json.loads(to_json(recorder.snapshot()))
    assert main(["trace", str(path)]) == 0  # the page goes next to it
    page = (tmp_path / "run.html").read_text(encoding="utf-8")
    assert page == to_html(load_trace(path)) and page.startswith("<!doctype html>")

    for name, problem in [("run.txt", "*.html"), ("no/run.html", "no directory"), ("x", "*.html")]:
        with pytest.raises(ValueError, match=re.escape(problem)):
            trace_path(tmp_path / name)
    (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "image.json").write_bytes(b"\x89PNG\xff\x00")
    newer = {**recorder.snapshot(), "version": 2}
    (tmp_path / "newer.json").write_text(to_json(newer), encoding="utf-8")
    for name, problem in [
        ("list.json", "is not a nanoserve trace"),
        ("image.json", "is not a nanoserve trace"),
        ("newer.json", "version 2"),
        ("missing.json", "No such file"),
    ]:
        with pytest.raises(SystemExit):
            main(["trace", str(tmp_path / name)])
        assert problem in capsys.readouterr().err


# -- the command line ------------------------------------------------------------


def test_the_demo_shows_everything_the_page_explains(tmp_path, capsys):
    assert main(["demo", "-o", str(tmp_path / "run.json")]) == 0
    assert "12 requests" in capsys.readouterr().err
    trace = load_trace(tmp_path / "run.json")
    steps = trace["steps"]
    entries = [entry for step in steps for entry in work(step)]
    assert {step["held"][1] for step in steps if "held" in step} == {
        "budget", "seqs", "blocks", "preemption"
    }  # fmt: skip
    assert {entry[6] for entry in entries} == {None, "budget", "blocks", "length"}
    assert 1 <= sum(len(step.get("preempted", ())) for step in steps) <= 8
    drafts, accepted = (sum(entry[i] for entry in entries) for i in (4, 5))
    assert 0.3 < accepted / drafts < 0.8  # both kinds are to be seen
    chats = [r for r in trace["requests"] if r["id"].startswith("chat")]
    assert sum(r["cached"] == demo.SYSTEM_PROMPT for r in chats) >= len(chats) - 1
    assert all(r["reason"] == "length" for r in trace["requests"])
    assert 50 < len(steps) < 120


def test_the_demo_takes_settings(tmp_path, capsys):
    page = tmp_path / "run.html"
    argv = ["demo", "-o", str(page), "--num-blocks", "100", "--num-speculative-tokens", "0"]
    assert main([*argv, "--no-prefix-caching"]) == 0
    said = capsys.readouterr().err
    assert "0 preemptions" in said and "draft" not in said and "0 of 1,777 prompt tokens" in said
    assert '"num_blocks":100' in page.read_text(encoding="utf-8")


def test_serve_records_when_asked(qwen2, monkeypatch, capsys):
    served = []
    monkeypatch.setattr("nanoserve.server.serve", lambda *args: served.append(args))
    argv = ["serve", str(qwen2[0]), "--port", "8123"]
    assert main(argv) == 0
    assert "trace" not in capsys.readouterr().err
    assert main([*argv, "--trace", "--served-model-name", "tiny"]) == 0
    assert "http://127.0.0.1:8123/trace " in capsys.readouterr().err
    (plain, *address), (recording, *_) = served
    assert address == [qwen2[0].name, "127.0.0.1", 8123]
    assert plain.recorder is None and recording.recorder.title == "tiny"


def test_generate_can_record_itself(qwen2, tmp_path, capsys):
    path = tmp_path / "run.json"
    argv = ["generate", str(qwen2[0]), "--prompt", "quick brown", "--max-tokens", "4"]
    assert main([*argv, "--trace", str(path)]) == 0
    trace = load_trace(path)
    assert trace["title"] == qwen2[0].name
    assert "brown" not in path.read_text(encoding="utf-8")
    assert sum(entry[3] for step in trace["steps"] for entry in work(step)) == 4
    with pytest.raises(SystemExit):
        main(["generate", "no/such/model", "--prompt", "x", "--trace", "run.pdf"])
    assert "run.pdf" in capsys.readouterr().err  # said before anything is loaded

"""A flight recorder: every step of a real run, written down as it happens.

    recorder = engine.record()
    ...                           # use the engine as always
    recorder.save("run.html")     # a page that replays the run, or "run.json" for the data

The page is ``trace.html`` with the data inside: one file that loads nothing from anywhere.

Nothing in a trace is worked out afterwards.  The scheduler names its reasons when it decides
(``Limit``, ``Preemption``), the block pool lists the cached blocks it overwrites, and the
recorder reads the rest off the requests before and after the model has run.  It looks only at
what a step can have changed, never at the whole KV cache, so its cost does not grow with the
cache.

Prompts, outputs and token ids are not recorded, because traces get passed around: a trace says
how many tokens a request had, not which.  It does hold the request ids.

Format, version 1.  Times are seconds since the recording started; a request is known by its
number ``n``, which counts arrivals; keys and trailing fields that would say "none" are left out::

    format, version
    title       what was recorded, in the words of whoever recorded it
    engine      the model's shape and the engine's settings
    dropped     how many older steps were forgotten: only the latest ``max_steps`` are kept
    requests    those that were in the batch or in the queue in at least one of the steps:
                  {n, id, prompt, output, cached, arrival, first, finish, reason, preempted}
                  prompt, output, cached: numbers of tokens; cached: the part of the prompt that
                  was found in the prefix cache; first: time of the first token; reason: "stop",
                  "length" or "abort"; preempted: how many times it had to start over, because
                  others needed its blocks or because a step had failed
    before      the KV cache before the first step: {cached: [block, ...],
                  tables: [[n, block, ...], ...]}, where cached blocks are free but still hold a
                  prefix, a table lists a request's blocks in order, and all others are empty
    steps       {t, dt, arrived, run, wait, held, work, took, evicted, admitted, preempted, done,
                  error, after}

A step, in the order in which things happen::

    t, dt       when it started and how long it took
    arrived     [n, ...]: requests that joined the queue since the step before
    preempted   [[n, m, block, ...], ...]: n lost its blocks because m needed one (n itself, if it
                  was the youngest).  Its blocks still hold a cached prefix, except those listed
                  and those taken again in this step
    took        [[n, block, ...], ...]: blocks added to n's table.  When n was admitted, the first
                  position / block_size of them came from the prefix cache
    evicted     [block, ...]: those among them that held a cached prefix, which is now lost
    admitted    [n, ...]: requests that joined the batch
    run, wait   how many requests were in the batch and in the queue while the model ran
    held        [n, reason]: n was the first in the queue and was not admitted; the reason is
                  "budget", "seqs", "blocks" or "preemption" (see ``Limit``)
    work        [[n, position, tokens, emitted, drafts, accepted, cut], ...]: n had ``position``
                  tokens in the cache and computed ``tokens`` more, the last ``drafts`` of them
                  proposals of the draft model.  Left out: 1, 1, 0, 0, none, a plain decode.  cut
                  says why it got less than it could have used
    done        [[n, block, ...], ...]: requests that finished in this step or were aborted before
                  the next one, with blocks listed as under ``preempted``
    error       the exception, if the step failed; its work is lost and the engine starts over
    after       the KV cache after a failed step, like ``before``
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import parse_dtype
from .request import Request
from .scheduler import ScheduledRequest, SchedulerOutput

if TYPE_CHECKING:
    from .engine import LLMEngine

FORMAT, VERSION = "nanoserve-trace", 1

#: tokens, emitted, drafts, accepted, cut: what a work entry means when it does not say.
WORK_DEFAULTS = (1, 1, 0, 0, None)

#: Where ``trace.html`` takes the data.
PLACEHOLDER = "{{TRACE}}"


def _shorten(entry: tuple[Any, ...]) -> tuple[Any, ...]:
    """Leave out the fields at the end of a work entry that have their default value."""
    end = len(entry)
    while end > 2 and entry[end - 1] == WORK_DEFAULTS[end - 3]:
        end -= 1
    return entry[:end]


class BlockMap:
    """What every KV cache block holds, as a trace tells it.

    ``start`` and ``end`` replay a step: between them is what the cache looked like while the
    model ran, after both what it looked like when the step was over.
    """

    def __init__(self, cached: Iterable[int] = (), tables: Iterable[Sequence[int]] = ()) -> None:
        self.cached = set(cached)  # blocks that nobody uses but that still hold a prefix
        self.tables = {n: list(blocks) for n, *blocks in tables}
        self.users = Counter(b for table in self.tables.values() for b in table)

    def start(self, step: dict[str, Any]) -> None:
        for n, _, *emptied in step.get("preempted", ()):
            self._release(n, emptied)
        for n, *blocks in step.get("took", ()):
            self.tables.setdefault(n, []).extend(blocks)
            self.users.update(blocks)
            self.cached.difference_update(blocks)

    def end(self, step: dict[str, Any]) -> None:
        if "after" in step:
            vars(self).update(vars(BlockMap(**step["after"])))
        for n, *emptied in step.get("done", ()):
            self._release(n, emptied)

    def _release(self, n: int, emptied: Sequence[int]) -> None:
        for block in self.tables.pop(n, ()):
            self.users[block] -= 1
            if not self.users[block]:
                del self.users[block]
                self.cached.add(block)
        self.cached.difference_update(emptied)

    def to_dict(self) -> dict[str, Any]:
        tables = [[n, *table] for n, table in self.tables.items()]
        return {"cached": sorted(self.cached), "tables": tables}


@dataclass
class _Tracked:
    """A request that is not finished yet."""

    request: Request
    row: dict[str, Any]  # its entry under "requests"
    table: list[int] = field(default_factory=list)  # the blocks it held when last looked at
    position: int = 0  # tokens in the cache when the current step began
    accepted: int = 0  # draft tokens accepted before the current step


class Recorder:
    """Writes down what an engine does; made by :meth:`LLMEngine.record`.

    The engine calls ``arrived``, ``aborted``, ``step`` and ``scheduled``, all from the thread that
    drives it.  ``snapshot`` and ``save`` may be called from any thread at any time.  The lock
    is held only while a finished step is filed or the lists are copied, so neither side ever waits
    for a forward pass.
    """

    def __init__(self, engine: LLMEngine, max_steps: int = 4000, title: str = "") -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.engine = engine
        self.max_steps = max_steps
        self.title = title
        self._about = _describe(engine)
        self._zero = time.perf_counter()
        self._lock = threading.Lock()
        self._numbers = itertools.count()
        self._tracked: dict[Request, _Tracked] = {}
        self._rows = {row["n"]: row for row in map(self._track, engine.requests.values())}
        self._arrived: list[dict[str, Any]] = []  # rows of requests that no step has seen yet
        self._steps: deque[dict[str, Any]] = deque()
        self._dropped = 0
        self._before = BlockMap(**self._look())  # the cache may be in use already
        self._sched = SchedulerOutput()  # of the step in progress
        self._note: dict[str, Any] = {}

    # -- called by the engine ---------------------------------------------

    def arrived(self, req: Request) -> None:
        self._arrived.append(self._track(req))

    def aborted(self, req: Request) -> None:
        """A request was taken out between two steps: that is noted with the earlier one."""
        row = self._tracked[req].row
        if row in self._arrived:  # it came and went between two steps
            self._arrived.remove(row)
            del self._tracked[req]
            return
        with self._lock:
            gone = self._release(req)
            if self._steps:  # a new dictionary, because a snapshot may be holding the old one
                last = self._steps[-1]
                self._steps[-1] = {**last, "done": [*last.get("done", ()), gone]}
            else:
                self._before.end({"done": [gone]})
                del self._rows[gone[0]]

    @contextmanager
    def step(self) -> Iterator[None]:
        """Goes around one step of the engine, which calls ``scheduled`` inside."""
        started = time.perf_counter()
        self._sched, self._note = SchedulerOutput(), {}
        try:
            yield
        except BaseException as exc:
            self._note["error"] = type(exc).__name__  # its message might quote a prompt
            raise
        finally:
            if self._note:  # there was something to do
                self._file(started, time.perf_counter())

    def scheduled(self, sched: SchedulerOutput) -> None:
        """What the scheduler decided, read before the model runs and the requests move on."""
        if not sched.scheduled:
            return
        self._sched = sched
        scheduler, block_size = self.engine.scheduler, self.engine.kv.block_size
        preempted = []
        for p in sched.preempted:
            victim, needed_by = self._tracked[p.victim], self._tracked[p.needed_by]
            preempted.append([victim.row["n"], needed_by.row["n"], *self._emptied(victim)])
        took, admitted = [], []
        for s in sched.scheduled:
            tracked = self._tracked[s.request]
            tracked.position = s.request.num_computed_tokens
            known = len(tracked.table)
            if not known:
                admitted.append(tracked.row["n"])
            if tracked.position + s.num_new_tokens > known * block_size:
                blocks = self.engine.kv.block_table(s.request.request_id)[known:]
                tracked.table += blocks
                took.append([tracked.row["n"], *blocks])
        held = None
        if sched.held_back:
            held = [self._tracked[scheduler.waiting[0]].row["n"], sched.held_back.value]
        self._note = {
            "arrived": [row["n"] for row in self._arrived],
            "run": len(scheduler.running),
            "wait": len(scheduler.waiting),
            "held": held,
            "took": took,
            "evicted": sched.evicted,
            "admitted": admitted,
            "preempted": preempted,
        }

    # -- reading ----------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """The recording so far, in the format described at the top of this module."""
        with self._lock:
            return {
                "format": FORMAT,
                "version": VERSION,
                "title": self.title,
                "engine": self._about,
                "dropped": self._dropped,
                "requests": [dict(row) for row in self._rows.values()],
                "before": self._before.to_dict(),
                "steps": list(self._steps),
            }

    def save(self, path: str | Path) -> Path:
        """Write the recording so far: ``*.html`` is the page, ``*.json`` the data."""
        return save_trace(self.snapshot(), path)

    # -- details ----------------------------------------------------------

    def _seconds(self, clock: float) -> float:
        return round(clock - self._zero, 6)

    def _track(self, req: Request) -> dict[str, Any]:
        n = next(self._numbers)
        row = {
            "n": n,
            "id": req.request_id,
            "prompt": req.num_prompt_tokens,
            "output": 0,
            "arrival": self._seconds(req.arrival_time),
        }
        tracked = self._tracked[req] = _Tracked(req, row, accepted=req.spec_accepted)
        self._update(tracked)
        return row

    def _file(self, started: float, ended: float) -> None:
        """The step is over: add what came of it, and forget the oldest one if need be."""
        note, sched = self._note, self._sched
        with self._lock:
            self._rows.update((row["n"], row) for row in self._arrived)
            self._arrived = []
            for p in sched.preempted:
                self._update(self._tracked[p.victim])
            note["work"] = [self._work(s) for s in sched.scheduled]
            note["done"] = [self._release(s.request) for s in sched.scheduled if s.request.finished]
            if "error" in note:
                for tracked in self._tracked.values():
                    self._update(tracked)
                note["after"] = self._look()
            step = {"t": self._seconds(started), "dt": round(ended - started, 6)}
            self._steps.append(step | {key: note[key] for key in _NOTES if note.get(key)})
            if len(self._steps) > self.max_steps:
                self._forget(self._steps.popleft())

    def _forget(self, step: dict[str, Any]) -> None:
        """Fold a step into the cache the trace starts from; whoever left in it is gone for good."""
        self._before.start(step)
        self._before.end(step)
        for n, *_ in step.get("done", ()):
            del self._rows[n]
        self._dropped += 1

    def _work(self, s: ScheduledRequest) -> tuple[Any, ...]:
        req, tracked = s.request, self._tracked[s.request]
        emitted = req.num_output_tokens - tracked.row["output"]
        accepted = req.spec_accepted - tracked.accepted
        tracked.accepted = req.spec_accepted
        self._update(tracked)
        cut = s.cut_by.value if s.cut_by else None
        return _shorten(
            (
                tracked.row["n"],
                tracked.position,
                s.num_new_tokens,
                emitted,
                s.num_spec_tokens,
                accepted,
                cut,
            )
        )

    def _update(self, tracked: _Tracked) -> None:
        """Copy the facts, so that a trace does not run ahead of its last step."""
        req, row = tracked.request, tracked.row
        row["output"] = req.num_output_tokens
        if req.num_cached_tokens >= 0:
            row["cached"] = req.num_cached_tokens
        if req.first_token_time is not None:
            row["first"] = self._seconds(req.first_token_time)
        if req.finish_time is not None:
            row["finish"], row["reason"] = self._seconds(req.finish_time), req.finish_reason
        if req.num_preemptions:
            row["preempted"] = req.num_preemptions

    def _release(self, req: Request) -> list[int]:
        """A request is finished or aborted: ``[n, emptied block, ...]``."""
        tracked = self._tracked.pop(req)
        self._update(tracked)
        return [tracked.row["n"], *self._emptied(tracked)]

    def _emptied(self, tracked: _Tracked) -> list[int]:
        """The request has let go of its blocks: which of them hold nothing now?"""
        blocks, tracked.table = tracked.table, []
        pool = self.engine.kv.pool.blocks
        return [b for b in blocks if pool[b].ref_count == 0 and pool[b].block_hash is None]

    def _look(self) -> dict[str, Any]:
        """Read the whole KV cache: where a recording starts, and after a failed step."""
        kv = self.engine.kv
        for tracked in self._tracked.values():
            tracked.table = kv.block_table(tracked.request.request_id)
        return {
            "cached": sorted(i for i, b in kv.pool.free.items() if b.block_hash is not None),
            "tables": [[t.row["n"], *t.table] for t in self._tracked.values() if t.table],
        }


#: The keys of a step after ``t`` and ``dt``, in the order they are written.
_NOTES = ("arrived", "run", "wait", "held", "work", "took", "evicted", "admitted", "preempted",
          "done", "error", "after")  # fmt: skip


def _describe(engine: LLMEngine) -> dict[str, Any]:
    from . import __version__

    model, config = engine.model_config, engine.config
    return {
        "nanoserve": __version__,
        "model_type": model.model_type,
        "num_layers": model.num_layers,
        "hidden_size": model.hidden_size,
        "device": str(engine.device),
        "dtype": str(parse_dtype(config.dtype)).removeprefix("torch."),
        "block_size": engine.kv.block_size,
        "num_blocks": engine.kv.num_blocks,
        "max_num_seqs": config.max_num_seqs,
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "max_model_len": engine.max_model_len,
        "num_speculative_tokens": engine.scheduler.num_spec_tokens,
        "enable_prefix_caching": config.enable_prefix_caching,
    }


# -- files ---------------------------------------------------------------------


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def to_json(trace: dict[str, Any]) -> str:
    """One request or step per line, so that a trace can be read and searched as text."""

    def text(value: Any) -> str:
        if isinstance(value, list) and value:
            return "[\n" + ",\n".join(map(_dumps, value)) + "\n]"
        return _dumps(value)

    return "{" + ",\n".join(f"{_dumps(k)}:{text(v)}" for k, v in trace.items()) + "}\n"


def to_html(trace: dict[str, Any]) -> str:
    """The page that replays a trace, with the trace inside."""
    page = files("nanoserve").joinpath("trace.html").read_text(encoding="utf-8")
    before, after = page.split(PLACEHOLDER)
    # Only strings can hold a "<", and JSON has another way to spell it: whatever a request is
    # called, it cannot end the <script> element that the data sits in.
    return before + to_json(trace).replace("<", "\\u003c") + after


def trace_path(path: str | Path) -> Path:
    """Check early that a trace can be saved under this name."""
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".html", ".json"):
        raise ValueError(f"a trace is saved as *.html (page) or *.json (data), not {path.name!r}")
    if not path.parent.is_dir():
        raise ValueError(f"there is no directory {path.parent}")
    return path


def save_trace(trace: dict[str, Any], path: str | Path) -> Path:
    path = trace_path(path)
    text = to_html(trace) if path.suffix.lower() == ".html" else to_json(trace)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def load_trace(path: str | Path) -> dict[str, Any]:
    """Read a trace that was saved as JSON."""
    try:
        trace = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except ValueError:  # not JSON, or not even text
        trace = None
    if not isinstance(trace, dict) or trace.get("format") != FORMAT:
        raise ValueError(f"{path} is not a nanoserve trace (*.json)")
    if trace.get("version") != VERSION:
        raise ValueError(
            f"{path} is a trace of version {trace.get('version')}; "
            f"this nanoserve reads version {VERSION}"
        )
    return trace

"""One long prompt among short chats: what the token budget does to everybody's pauses.

Eight people ask short questions behind the same system prompt.  While they are being answered,
somebody sends a document of about a thousand tokens.  With a large token budget it is computed
in a single step, and nobody gets a token until that step is done; with a small one it is cut
into pieces, and the others get a token with each of them.

    nanoserve serve HuggingFaceTB/SmolLM2-360M-Instruct --trace
    python benchmarks/long_prompt.py

Then open http://127.0.0.1:8000/trace, repeat it with ``--max-num-batched-tokens 128``, and
compare the longest pause.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from itertools import pairwise

from openai import AsyncOpenAI

SYSTEM = (
    "You are the assistant of a small public library. Answer in plain words and in at most three "
    "sentences. The library is open from Tuesday to Saturday, from ten in the morning to six in "
    "the evening. Members may borrow up to eight books for four weeks. Returning a book late "
    "costs twenty cents a day. Reservations are free, and a reserved book is kept at the desk for "
    "seven days. Children need the signature of a parent to become members. There are six "
    "computers, which anybody may use for an hour a day, and a printer that costs ten cents a "
    "page. If you do not know something, say so and point to the desk."
)
QUESTIONS = (
    "When are you open?",
    "How many books can I borrow at once?",
    "What does it cost to bring a book back two weeks late?",
    "Can my ten year old daughter become a member?",
    "Can I print a twelve page letter with you, and what does it cost?",
    "I reserved a book last week. How long do you keep it for me?",
    "Do you have newspapers from the 1950s?",
    "How long may I use a computer?",
)
DOCUMENT = "Summarize the following notes in one sentence.\n\n" + "\n".join(
    f"{day}. On day {day} of the month {3 * day + 7} people visited the library, {2 * day + 5} of "
    f"them for the first time, and they borrowed {11 * day + 3} books in total."
    for day in range(1, 25)
)


async def ask(
    client: AsyncOpenAI, model: str, delay: float, messages: list[dict], max_tokens: int
) -> str:
    """Send one request after ``delay`` seconds; report when its text came, as the client saw it."""
    await asyncio.sleep(delay)
    sent = time.perf_counter()
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0,
        max_tokens=max_tokens,
        extra_body={"ignore_eos": True},  # the same amount of work in every run
    )
    times = [time.perf_counter() async for chunk in stream if chunk.choices[0].delta.content]
    pause = max(b - a for a, b in pairwise(times))
    return f"{times[0] - sent:11.2f} s {pause:13.2f} s {times[-1] - sent:8.2f} s"


async def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="address of the server")
    ap.add_argument(
        "--document-after",
        type=float,
        default=4.5,
        metavar="SECONDS",
        help="when to send the document (default: 4.5; earlier for a faster machine)",
    )
    args = ap.parse_args()

    client = AsyncOpenAI(base_url=f"{args.url}/v1", api_key="unused", max_retries=0)
    model = (await client.models.list()).data[0].id
    jobs = []
    for i, question in enumerate(QUESTIONS):
        chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        # The first one has a second to itself, so that the others find the system prompt cached.
        jobs.append(ask(client, model, 1.0 + 0.2 * i if i else 0.0, chat, 64))
    document = [{"role": "user", "content": DOCUMENT}]
    jobs.append(ask(client, model, args.document_after, document, 40))
    print("request     first token  longest pause      all")
    names = [*(f"chat {i}" for i in range(1, len(QUESTIONS) + 1)), "document"]
    for name, line in zip(names, await asyncio.gather(*jobs), strict=True):
        print(f"{name:10}{line}")


if __name__ == "__main__":
    asyncio.run(main())

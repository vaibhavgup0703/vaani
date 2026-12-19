"""Compare post-call extraction models on the saved calls (data/calls/*.json).

    .\\.venv\\Scripts\\python.exe -m evals.compare_postcall
    .\\.venv\\Scripts\\python.exe -m evals.compare_postcall gpt-4o-mini gpt-6-luna

Every model reads the same transcripts and call events. Reported per model:
  ok       : a record came back
  truth    : disposition matches the call's own tool events, where those decide it
             (mark_dnc -> dnc, end_call outcome -> that outcome)
  agree    : disposition / score / business_type same as the reference model
  products : average overlap (Jaccard) of products_of_interest with the reference
  secs     : median seconds per extraction
The calls are your own test calls: they are sent to OpenAI to be read.
"""
from __future__ import annotations

import asyncio
import glob
import json
import statistics
import sys
import time
from types import SimpleNamespace

from vaani import postcall
from vaani.settings import settings
from vaani.tenant import Tenant

MODELS = ["gpt-4o-mini", "gpt-6-luna"]   # first = reference
PARALLEL = 3          # per model; stay clear of rate limits
RETRIES = 3


def load_calls() -> list[dict]:
    calls = []
    for path in sorted(glob.glob("data/calls/*.json")):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("transcript"):
            calls.append({"id": d["call_id"], "transcript": d["transcript"], "events": d.get("events", [])})
    return calls


def truth_disposition(events: list[dict]) -> str | None:
    """The disposition the call's own events decide, or None if they do not."""
    for e in events:
        if e.get("kind") == "mark_dnc":
            return "dnc"
    for e in reversed(events):
        if e.get("kind") == "end_call" and e.get("outcome"):
            if e["outcome"] == "not_interested" and any(x.get("kind") == "flag_human" for x in events):
                return None          # the agent contradicted itself (the order of 16 Dec)
            return e["outcome"]
    return None


async def run_model(model: str, tenant: Tenant, calls: list[dict]) -> dict[str, tuple[dict | None, float]]:
    sem = asyncio.Semaphore(PARALLEL)
    results: dict[str, tuple[dict | None, float]] = {}

    async def one(call: dict) -> None:
        state = SimpleNamespace(transcript=call["transcript"], events=call["events"])
        async with sem:
            for attempt in range(RETRIES):
                started = time.time()
                record = await postcall.extract(tenant, state, model=model)
                if record is not None or attempt == RETRIES - 1:
                    results[call["id"]] = (record, time.time() - started)
                    return
                await asyncio.sleep(5 * (attempt + 1))   # rate limit or transient error: back off

    await asyncio.gather(*(one(c) for c in calls))
    return results


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = {x.lower() for x in a}, {x.lower() for x in b}
    return 1.0 if not sa and not sb else len(sa & sb) / len(sa | sb)


def report(models: list[str], calls: list[dict], all_results: dict) -> None:
    ref = models[0]
    truths = {c["id"]: truth_disposition(c["events"]) for c in calls}
    decided = [cid for cid, t in truths.items() if t]
    print(f"\n{len(calls)} calls; {len(decided)} have a disposition decided by their own events. Reference: {ref}\n")
    print(f"{'model':26} {'ok':>7} {'truth':>8} {'disp=ref':>9} {'score=ref':>10} {'btype=ref':>10} {'products':>9} {'secs':>6}")
    for m in models:
        res = all_results[m]
        ok = [cid for cid, (r, _) in res.items() if r is not None]
        truth_hits = sum(1 for cid in decided if res.get(cid, (None,))[0] and res[cid][0]["disposition"] == truths[cid])
        both = [cid for cid in ok if all_results[ref].get(cid, (None,))[0] is not None]
        agree = lambda field: sum(1 for cid in both if res[cid][0][field] == all_results[ref][cid][0][field])
        prod = statistics.mean(jaccard(res[cid][0]["products_of_interest"], all_results[ref][cid][0]["products_of_interest"])
                               for cid in both) if both else 0.0
        secs = statistics.median(t for _, t in res.values()) if res else 0.0
        print(f"{m:26} {len(ok):>3}/{len(calls):<3} {truth_hits:>3}/{len(decided):<4} "
              f"{agree('disposition'):>4}/{len(both):<4} {agree('score'):>5}/{len(both):<4} {agree('business_type'):>5}/{len(both):<4} "
              f"{prod:>9.2f} {secs:>6.1f}")
    print("\nDisposition disagreements with the call's own events:")
    for cid in decided:
        row = [f"{m}={(all_results[m].get(cid, (None,))[0] or {}).get('disposition', 'FAILED')}" for m in models]
        if any(not r.endswith("=" + truths[cid]) for r in row):
            print(f"  {cid}: events say {truths[cid]:16} | " + "  ".join(row))


async def main(models: list[str]) -> None:
    tenant = Tenant.load(settings.default_tenant)
    calls = load_calls()
    all_results = {}
    for m in models:                       # one model at a time: clearer rate limits and timings
        print(f"running {m} on {len(calls)} calls ...", flush=True)
        all_results[m] = await run_model(m, tenant, calls)
    report(models, calls, all_results)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or MODELS))

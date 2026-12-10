"""Score tool calls against the expected call in eval/dataset.jsonl.

For every assistant turn on a tool question:

* ``language``: Whisper detected the language the sentence was spoken in;
* ``function``: the expected tool was called (other calls in the same turn are allowed);
* ``args``: one call of that tool has exactly the expected arguments: every
  expected value matches, free-text arguments (ticket description, handbook
  question) are present and not empty, and no other argument is set. "2" and 2
  count as equal, and so do "High" and "high";
* ``section`` (handbook questions only): the handbook section the answer needs
  came back as the first search hit.

Turns are scored twice when the eval has both: from the recording (STT errors
included) and from the reference text (the LLM alone). The gap between the two
is what speech recognition costs.

Usage:
    python -m eval.function_accuracy results/eval_raw.jsonl
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from typing import Any, Iterable

from eval.wer import load

LEGACY_NAMES = {"ask_manual": "ask_knowledge"}


def _canon(value: Any) -> Any:
    if isinstance(value, str):
        v = value.strip().lower()
        return int(v) if v.lstrip("-").isdigit() else v
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def args_match(expected: dict[str, Any], free: list[str], actual: dict[str, Any]) -> bool:
    actual = {k: v for k, v in actual.items() if v not in (None, "", [], {})}
    for k, v in expected.items():
        if k not in actual or _canon(actual[k]) != _canon(v):
            return False
    for k in free:
        if not isinstance(actual.get(k), str) or not actual[k].strip():
            return False
    return set(actual) <= set(expected) | set(free)


def score_turn(item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Score one turn. ``record`` needs ``language`` and ``tool_calls`` [{name, args, result}]."""
    # ask_manual was renamed to ask_knowledge on Day 10; older raw results still score.
    calls = [dict(c, name=LEGACY_NAMES.get(c["name"], c["name"])) for c in record.get("tool_calls", [])]
    same = [c for c in calls if c["name"] == item["function"]]
    hit = next((c for c in same if args_match(item["args"], item["free_args"], c["args"])), None)
    out = {
        "language": record["language"] == item["lang"],
        "function": bool(same),
        "args": hit is not None,
        "called": [c["name"] for c in calls],
    }
    if item.get("section"):
        first = (hit or (same[0] if same else {})).get("result", {}).get("sections") or [{}]
        out["section"] = str(first[0].get("source", "")).endswith("#" + item["section"])
    return out


def score(rows: Iterable[dict[str, Any]], dataset: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Accuracy per input kind ('audio', 'text') and language, over all repetitions."""
    tally: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    by_function: dict[tuple[str, str], list[bool]] = defaultdict(list)
    failures: list[dict[str, Any]] = []
    for r in rows:
        item = dataset.get(r["id"])
        if not item or item["route"] != "tool" or "tool_calls" not in r:
            continue
        s = score_turn(item, r)
        t = tally[(r["kind"], r["lang"])]
        for key in ("language", "function", "args", "section"):
            if key in s and not (key == "language" and r["kind"] == "text"):
                t[key].append(s[key])
        by_function[(r["kind"], item["function"])].append(s["args"])
        if not s["args"]:
            failures.append({"id": r["id"], "kind": r["kind"], "rep": r.get("rep", 0),
                             "transcript": r.get("transcript", item["text"]),
                             "expected": {"function": item["function"], **item["args"]},
                             "got": [{"name": c["name"], **c["args"]} for c in r["tool_calls"]]})
    summary = {f"{kind}/{lang}": {k: _rate(v) for k, v in t.items()} for (kind, lang), t in sorted(tally.items())}
    functions = {f"{kind}/{fn}": _rate(v) for (kind, fn), v in sorted(by_function.items())}
    return {"summary": summary, "by_function": functions, "failures": failures}


def _rate(values: list[bool]) -> dict[str, Any]:
    return {"ok": sum(values), "n": len(values), "rate": round(sum(values) / len(values), 4) if values else None}


def load_dataset(path: str = "eval/dataset.jsonl") -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in load(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="results/eval_raw.jsonl")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = score(load(args.raw), load_dataset(args.dataset))
    for group, metrics in res["summary"].items():
        print(group + ": " + ", ".join(f"{k} {m['ok']}/{m['n']} ({m['rate']:.0%})" for k, m in metrics.items()))
    for f in res["failures"]:
        print(f"  ✗ {f['id']} [{f['kind']}] {f['transcript']!r}: expected {f['expected']}, got {f['got']}")


if __name__ == "__main__":
    main()

"""Route check from text: does each question take the right path through the assistant?

Routes: ``tool`` (plant data), ``document`` (ask_knowledge found a section),
``general`` (no lookup: a marked general answer, or "I can't do that") and
``safety_refusal`` (safety question the documents don't cover; fixed reply, no LLM).

Each assistant-mode question of a dataset is sent as its reference text with the
right language (no STT), to the real LLM, for one company. Scored per question:

* ``route``: the expected route was taken (a deferred ticket counts as ``tool``);
* ``marker``: general answers start with "Generally speaking" / "Allgemein gesagt"
  (only for questions whose expected route is ``general``);
* ``function``/``args``: as in ``eval/function_accuracy.py``, for tool questions.

Usage:
    python -m eval.routes                                   # eval/dataset.jsonl, muster_metall
    python -m eval.routes --company muster_feinkost --dataset eval/routes_feinkost.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.function_accuracy import score_turn
from eval.wer import load


def expected_route(item: dict[str, Any]) -> str:
    if item["route"] == "tool":
        return "document" if item["function"] == "ask_knowledge" else "tool"
    if item["route"] == "out_of_scope":
        return "general"  # no tool can do it: the answer says so, without a lookup
    return item["route"]


def run(items: list[dict[str, Any]], company: str, model: str | None) -> list[dict[str, Any]]:
    from functions.company import load_company
    from functions.tools import ShopFloor
    from pipeline.llm import GENERAL_MARKER, make_assistant

    shop = ShopFloor.for_company(load_company(company))
    assistant = make_assistant("ollama", model, shop=shop)
    assistant.confirm = lambda name, args: None  # like the live app: tickets wait for a yes
    assistant.warmup()
    rows = []
    for item in items:
        assistant.reset()
        r = assistant.respond(item["text"], item["lang"])
        route = "tool" if r.route == "confirm" else r.route
        row = {
            "id": item["id"], "lang": item["lang"], "text": item["text"], "expected": expected_route(item),
            "route": route, "answer": r.text, "ms": r.total_ms, "first_token_ms": r.first_token_ms,
            "tool_calls": [{"name": c.name, "args": c.args, "result": c.result} for c in r.tool_calls],
        }
        row["route_ok"] = row["route"] == row["expected"]
        if row["expected"] == "general" and item["route"] == "general":
            row["marker_ok"] = r.text.strip().startswith(GENERAL_MARKER[item["lang"]])
        if item["route"] == "tool":
            s = score_turn(item, {"language": item["lang"], "tool_calls": row["tool_calls"]})
            row["function_ok"], row["args_ok"] = s["function"], s["args"]
        rows.append(row)
        flag = "ok " if row["route_ok"] else "XX "
        print(f"{flag}{item['id']:8} {row['expected']:>14} -> {route:<14} {r.text[:90]!r}", flush=True)
    return rows


def summarize(rows: list[dict[str, Any]]) -> str:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["expected"]].append(r)
    out = ["| Expected route | Questions | Right route | Marker (general) | Function + args (tool) |", "|---|---|---|---|---|"]
    for route in ("tool", "document", "general", "safety_refusal"):
        rs = by.get(route)
        if not rs:
            continue
        ok = sum(r["route_ok"] for r in rs)
        marked = [r["marker_ok"] for r in rs if "marker_ok" in r]
        args = [r["args_ok"] for r in rs if "args_ok" in r]
        out.append(f"| {route} | {len(rs)} | {ok}/{len(rs)} | "
                   f"{f'{sum(marked)}/{len(marked)}' if marked else ''} | {f'{sum(args)}/{len(args)}' if args else ''} |")
    total = sum(r["route_ok"] for r in rows)
    out.append(f"| **all** | {len(rows)} | **{total}/{len(rows)} ({100 * total / max(len(rows), 1):.0f}%)** | | |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--company", default="muster_metall")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None, help="raw JSONL (default: results/routes_<company>.jsonl)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    items = [i for i in load(args.dataset) if i.get("mode", "assistant") == "assistant"]
    rows = run(items, args.company, args.model)
    out = Path(args.out or f"results/routes_{args.company}.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print()
    print(summarize(rows))
    for r in rows:
        if not r["route_ok"] or r.get("marker_ok") is False or r.get("args_ok") is False:
            calls = ", ".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in r["tool_calls"])
            print(f"- {r['id']} expected {r['expected']}, got {r['route']} [{calls}]: {r['answer'][:140]!r}")


if __name__ == "__main__":
    main()

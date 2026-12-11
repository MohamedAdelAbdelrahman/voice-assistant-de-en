"""Interpreter mode: translation quality from text, with and without the company glossary.

Three test sets, each translated DE -> EN and EN -> DE by the local LLM:

* **FLEURS** (``data/external/fleurs/pairs_test.jsonl``, fetched by
  ``scripts/fetch_datasets.py --pairs-only``): general Wikipedia sentences with
  professional reference translations. A standard benchmark, no plant vocabulary.
* **Shop floor** (``eval/interpreter_pairs.jsonl``): 40 sentences with the
  plants' technical words, for both example companies. Each item lists the
  target-language terms the glossary asks for. References written for this project.
* **Recorded** (``eval/dataset.jsonl``, mode ``interpreter``): the 6 interpreter
  sentences recorded on Day 6, from their reference text. The same sentences from
  audio, with latency, are in the ``eval.latency`` run.

Scores: chrF (sacrebleu, character n-grams; robust for German compounds and
better than BLEU on short sentences), the share of glossary terms that appear in
the translation, and the share of alarm codes and numbers that come through
unchanged.

Usage:
    python -m eval.interpreter                     # all sets, ~10 min
    python -m eval.interpreter --fleurs-n 20       # quicker
    python -m eval.interpreter --summary           # only rewrite results/interpreter.md
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from eval.wer import load

FLEURS_PAIRS = Path("data/external/fleurs/pairs_test.jsonl")
SHOPFLOOR = Path("eval/interpreter_pairs.jsonl")
DATASET = Path("eval/dataset.jsonl")
RAW = Path("results/interpreter_raw.jsonl")
REPORT = Path("results/interpreter.md")
FINDINGS = "## Findings"

_CODE = re.compile(r"\b[A-Z]{1,2}[- ]?\d{2,4}\b")
_NUMBER = re.compile(r"(?<![\w-])\d+(?:[.,]\d+)?(?![\w-])")


def chrf(hyps: list[str], refs: list[str]) -> float:
    import sacrebleu

    return round(sacrebleu.corpus_chrf(hyps, [refs]).score, 1) if hyps else float("nan")


_THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}\b)")


def protected_tokens(text: str) -> list[str]:
    """Alarm codes and machine names (E-512, TZ-210) and numbers written as digits.
    Thousands separators are dropped: "40.000" in German is "40,000" in English."""
    codes = [re.sub(r"[- ]", "", c) for c in _CODE.findall(text)]
    return codes + _NUMBER.findall(_THOUSANDS.sub("", _CODE.sub(" ", text)))


def kept(source: str, translation: str) -> tuple[int, int]:
    """(kept, total) protected tokens of ``source`` found unchanged in ``translation``."""
    want = protected_tokens(source)
    flat = re.sub(r"[- ]", "", _THOUSANDS.sub("", translation))
    return sum(1 for t in want if t in flat), len(want)


def term_hits(translation: str, terms: list[str]) -> tuple[int, int]:
    """(found, total) glossary terms in the translation (case-insensitive substring:
    covers plurals and German compounds such as "Spindellager")."""
    low = re.sub(r"[- ]", "", translation.lower())
    return sum(1 for t in terms if re.sub(r"[- ]", "", t.lower()) in low), len(terms)


def items(fleurs_n: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if FLEURS_PAIRS.exists():
        pairs = load(FLEURS_PAIRS)[:fleurs_n]
        for p in pairs:
            for lang, other in (("de", "en"), ("en", "de")):
                out.append({"set": "fleurs", "id": f"fleurs_{p['id']}_{lang}", "company": "muster_metall",
                            "lang": lang, "text": p[lang], "reference": p[other], "terms": []})
    else:
        print(f"{FLEURS_PAIRS} missing: run python scripts/fetch_datasets.py --pairs-only", file=sys.stderr)
    out += [{"set": "shopfloor", **i} for i in load(SHOPFLOOR)]
    out += [{"set": "recorded", "id": i["id"], "company": "muster_metall", "lang": i["lang"], "text": i["text"],
             "reference": i["reference"], "terms": []}
            for i in load(DATASET) if i.get("mode") == "interpreter"]
    return out


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    from functions.company import load_company
    from pipeline.interpreter import Interpreter

    glossaries = {c: load_company(c).glossary for c in ("muster_metall", "muster_feinkost")}
    it = Interpreter(model=args.model) if args.model else Interpreter()
    it.warmup()
    rows: list[dict[str, Any]] = []
    todo = items(args.fleurs_n)
    with RAW.open("w", encoding="utf-8") as f:
        for k, item in enumerate(todo, 1):
            # FLEURS has no plant words: one run, with the glossary (it rarely matches).
            for use_glossary in ((True,) if item["set"] == "fleurs" else (False, True)):
                it.glossary = glossaries[item["company"]] if use_glossary else {}
                translation = "".join(it.stream(item["text"], item["lang"])).strip()
                r = it.last
                found, n_terms = term_hits(translation, item["terms"])
                k_ok, k_n = kept(item["text"], translation)
                row = {**item, "glossary": use_glossary, "translation": translation,
                       "glossary_terms": [list(t) for t in it.last_terms],
                       "terms_found": found, "terms_total": n_terms, "kept": k_ok, "kept_total": k_n,
                       "dropped_script": it.last_dropped,
                       "first_token_ms": r.first_token_ms, "llm_ms": r.total_ms, "error": r.error}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{k:3d}/{len(todo)}] {item['id']} {translation[:90]}", flush=True)
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[str]:
    def group(set_: str, lang: str | None, glossary: bool) -> list[dict[str, Any]]:
        return [r for r in rows if r["set"] == set_ and (lang is None or r["lang"] == lang)
                and r["glossary"] == glossary and not r.get("error")]

    def pct(a: int, b: int) -> str:
        return f"{a / b:.0%} ({a}/{b})" if b else "–"

    n_fleurs = len({r["id"].rsplit("_", 1)[0] for r in rows if r["set"] == "fleurs"})
    L = [
        "# Interpreter mode: translation quality",
        "",
        "Generated by `python -m eval.interpreter`. Text in, text out (no STT, no TTS), "
        "`qwen2.5:3b` via Ollama, temperature 0.1. chrF from sacrebleu (0–100, higher is better). "
        "*Glossary terms*: the target-language term from `company.yaml` appears in the translation. "
        "*Codes and numbers kept*: alarm codes, machine names (E-512, TZ-210) and digits come through unchanged.",
        "",
        "| Test set | Direction | Sentences | chrF | chrF with glossary | Glossary terms | with glossary | Codes and numbers kept |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for set_, name in (("fleurs", f"FLEURS (general, {n_fleurs} pairs)"), ("shopfloor", "Shop floor (both companies)"),
                       ("recorded", "Recorded interpreter sentences (Day 6)")):
        for lang, direction in (("de", "DE → EN"), ("en", "EN → DE")):
            off, on = group(set_, lang, False), group(set_, lang, True)
            if not (off or on):
                continue
            c_off = chrf([r["translation"] for r in off], [r["reference"] for r in off]) if off else None
            c_on = chrf([r["translation"] for r in on], [r["reference"] for r in on]) if on else None
            t_off = pct(sum(r["terms_found"] for r in off), sum(r["terms_total"] for r in off))
            t_on = pct(sum(r["terms_found"] for r in on), sum(r["terms_total"] for r in on))
            last = on or off
            k = pct(sum(r["kept"] for r in last), sum(r["kept_total"] for r in last))
            L.append(f"| {name} | {direction} | {len(last)} | {c_off if off else '–'} | {c_on if on else '–'} | "
                     f"{t_off if off else '–'} | {t_on if on else '–'} | {k} |")

    ft = [r["first_token_ms"] for r in rows if r.get("first_token_ms") and r["set"] != "fleurs"]
    full = [r["llm_ms"] for r in rows if r.get("llm_ms") and r["set"] != "fleurs"]
    if ft:
        L += ["", f"LLM time on the shop-floor and recorded sentences: first token p50 "
                  f"{statistics.median(ft) / 1000:.2f} s, whole translation p50 {statistics.median(full) / 1000:.2f} s "
                  f"({len(ft)} translations)."]

    # Every shop-floor sentence where the glossary changed a term.
    changed = []
    by_id: dict[str, dict[bool, dict[str, Any]]] = {}
    for r in rows:
        if r["set"] == "shopfloor":
            by_id.setdefault(r["id"], {})[r["glossary"]] = r
    for i, pair in by_id.items():
        if False in pair and True in pair and pair[False]["terms_found"] != pair[True]["terms_found"]:
            changed.append((i, pair[False], pair[True]))
    if changed:
        L += ["", "Shop-floor sentences where the glossary changed the result:", "",
              "| Sentence | Without glossary | With glossary |", "|---|---|---|"]
        for i, a, b in changed:
            L.append(f"| {a['text']} | {a['translation']} ({a['terms_found']}/{a['terms_total']}) | "
                     f"{b['translation']} ({b['terms_found']}/{b['terms_total']}) |")
    leaks = [r for r in rows if r.get("dropped_script")]
    L += ["", f"Translations where characters in another script (Chinese) were dropped before TTS: "
              f"{len(leaks)} of {len(rows)}" + "".join(f"\n- {r['id']}: \"{r['translation']}\" (dropped \"{r['dropped_script']}\")"
                                                     for r in leaks)]
    lost = [r for r in rows if r["kept"] < r["kept_total"] and r["glossary"]]
    if lost:
        L += ["", "Codes or numbers changed:", ""]
        L += [f"- {r['id']}: \"{r['text']}\" → \"{r['translation']}\"" for r in lost[:12]]
    L.append("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fleurs-n", type=int, default=100, help="FLEURS pairs (each translated both ways)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--summary", action="store_true", help="only rewrite the report from the raw file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load(RAW) if args.summary else run(args)
    lines = summarize(rows)
    if REPORT.exists() and FINDINGS in (old := REPORT.read_text(encoding="utf-8")):
        lines += [FINDINGS + old.split(FINDINGS, 1)[1].rstrip(), ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

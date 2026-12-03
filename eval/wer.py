"""Word error rate per language, after text normalization.

Whisper and the reference sentences write the same words differently: "E-204",
"E204" and "E 204"; "acht Uhr" and "8 Uhr"; "What's" and "what's". None of these
is a recognition error, so both sides are normalized before counting:

* lower case, and hyphens and apostrophes removed ("Not-Aus" → "not aus", "what's" → "whats");
* letters and digits split apart ("e204" → "e 204"), so all spellings of an alarm code match;
* number words up to fifty turned into digits ("zwanzig" → "20", "twenty" → "20");
* all other punctuation dropped.

WER is computed over the whole language set (total errors / total reference
words), not averaged per sentence, so long and short sentences weigh by length.

Usage:
    python -m eval.wer results/eval_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import jiwer

_EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
             "eighteen", "nineteen", "twenty"]
_DE_UNITS = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn",
             "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn",
             "neunzehn", "zwanzig"]
NUMBER_WORDS: dict[str, dict[str, str]] = {
    "en": {w: str(i) for i, w in enumerate(_EN_UNITS)} | {"thirty": "30", "forty": "40", "fifty": "50"},
    # "ein"/"eine" are left alone: in German they are almost always the article.
    "de": {w: str(i) for i, w in enumerate(_DE_UNITS)} | {"dreißig": "30", "vierzig": "40", "fünfzig": "50"},
}


def normalize(text: str, lang: str) -> str:
    t = text.lower()
    t = re.sub(r"['’`]", "", t)  # what's → whats
    t = re.sub(r"(?<=\d)[.,](?=\d)", "", t)  # 1.500 / 3,5 → one number token
    t = re.sub(r"[^\w\s]|_", " ", t)  # punctuation and hyphens → space
    t = re.sub(r"(?<=[^\W\d])(?=\d)|(?<=\d)(?=[^\W\d])", " ", t)  # e204 → e 204
    words = NUMBER_WORDS.get(lang, {})
    return " ".join(words.get(w, w) for w in t.split())


def wer(references: list[str], hypotheses: list[str]) -> dict[str, Any]:
    """Corpus WER with the error breakdown (inputs must already be normalized)."""
    # jiwer rejects empty references; an empty hypothesis is fine (all deletions).
    out = jiwer.process_words(references, hypotheses)
    n = out.hits + out.substitutions + out.deletions
    return {
        "wer": round(out.wer, 4),
        "words": n,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
    }


def score(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-language WER from eval records (one STT record per file is used)."""
    by_lang: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    seen: set[str] = set()
    for r in rows:
        if r.get("kind") != "audio" or r["id"] in seen:
            continue  # STT is deterministic, so later repetitions add nothing
        seen.add(r["id"])
        by_lang[r["lang"]].append((r["id"], normalize(r["reference"], r["lang"]),
                                   normalize(r["transcript"], r["lang"])))
    result = {}
    for lang, items in sorted(by_lang.items()):
        refs, hyps = [i[1] for i in items], [i[2] for i in items]
        res = wer(refs, hyps)
        res["files"] = len(items)
        res["perfect"] = sum(ref == hyp for _, ref, hyp in items)
        res["per_file"] = {i: round(jiwer.wer(ref, hyp), 3) for i, ref, hyp in items}
        result[lang] = res
    return result


def load(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="results/eval_raw.jsonl")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for lang, res in score(load(args.raw)).items():
        worst = sorted(res["per_file"].items(), key=lambda kv: -kv[1])[:5]
        print(f"{lang}: WER {res['wer']:.1%} over {res['words']} words, {res['perfect']}/{res['files']} "
              f"files word-perfect (S {res['substitutions']}, D {res['deletions']}, I {res['insertions']}); "
              f"worst: " + ", ".join(f"{i} {w:.0%}" for i, w in worst))


if __name__ == "__main__":
    main()

"""Compare STT settings on the test recordings: end of speech → VAD trim → STT only.

Much faster than the full ``eval.latency`` run (no LLM/TTS), so it is used to pick
the settings worth a full re-run. Every recording is cut where the end-of-speech
detector declares the turn over (as in ``eval.latency``), trimmed, and transcribed
with each configuration.

Usage:
    python -m eval.stt_sweep --configs baseline one_pass --silence-ms 500 700 1000
    python -m eval.stt_sweep --summary results/stt_sweep_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from eval.latency import TRAILING_SILENCE_S, percentile
from eval.wer import load, normalize, wer

# name -> SpeechToText kwargs. All use the one-pass DE/EN choice and the encoder cache.
NEUTRAL = {"language_weights": {}, "initial_prompt": None}
CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {"model_size": "small", "beam_size": 5, "temperatures": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **NEUTRAL},
    "no_fallback": {"model_size": "small", "beam_size": 5, **NEUTRAL},
    "beam1": {"model_size": "small", "beam_size": 1, **NEUTRAL},
    "de_weight": {"model_size": "small", "beam_size": 5, "initial_prompt": None},
    "de_weight_prompt": {"model_size": "small", "beam_size": 5},  # = pipeline default
    "de_weight_beam1": {"model_size": "small", "beam_size": 1, "initial_prompt": None},
    "base_de_weight": {"model_size": "base", "beam_size": 5, "initial_prompt": None},
    "base_de_weight_prompt": {"model_size": "base", "beam_size": 5},
}


def cut_utterances(items: list[dict[str, Any]], silence_ms: int) -> dict[str, dict[str, Any]]:
    """Audio each item would hand to STT live, with the end-of-speech facts."""
    from pipeline.stt import SAMPLE_RATE, load_audio
    from pipeline.vad import EndOfSpeechDetector, VoiceActivityDetector

    vad = VoiceActivityDetector()
    eos = EndOfSpeechDetector(silence_ms=silence_ms, model=vad.model)
    silence = np.zeros(int(TRAILING_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
    out = {}
    for item in items:
        audio = np.concatenate([load_audio(item["audio"]), silence])
        eos.reset()
        end = len(audio)
        for i in range(0, len(audio), 512):
            if eos.feed(audio[i : i + 512]):
                end = min(len(audio), int(eos.detected_at_s * SAMPLE_RATE))
                break
        eos_wait = (eos.detected_at_s - eos.speech_end_s) * 1000 if eos.ended else TRAILING_SILENCE_S * 1000
        full = vad.trim(audio)
        seg = vad.trim(audio[:end])
        out[item["id"]] = {"audio": seg.audio, "eos_wait_ms": eos_wait,
                           "cut_early": bool(full.has_speech and full.end_s > end / SAMPLE_RATE)}
    return out


def run(args: argparse.Namespace) -> None:
    from pipeline.stt import SpeechToText

    items = [i for i in load(args.dataset) if Path(i["audio"]).exists()]
    if args.ids:
        items = [i for i in items if i["id"] in set(args.ids)]
    cuts = {ms: cut_utterances(items, ms) for ms in args.silence_ms}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.append:
        out.write_text("", encoding="utf-8")
    for name in args.configs:
        kwargs = CONFIGS[name]
        print(f"loading {name}: {kwargs}", flush=True)
        stt = SpeechToText(**kwargs)
        stt.warmup()
        for ms, utts in cuts.items():
            with out.open("a", encoding="utf-8") as f:
                for rep in range(args.reps):
                    for item in items:
                        u = utts[item["id"]]
                        t = time.perf_counter()
                        tr = stt.transcribe(u["audio"])
                        stt_ms = (time.perf_counter() - t) * 1000
                        f.write(json.dumps({
                            "config": name, "silence_ms": ms, "rep": rep, "id": item["id"], "lang": item["lang"],
                            "reference": item["text"], "transcript": tr.text, "language": tr.language,
                            "stt_ms": round(stt_ms, 1), "eos_wait_ms": round(u["eos_wait_ms"], 1),
                            "cut_early": u["cut_early"],
                        }, ensure_ascii=False) + "\n")
            print(summary_line(name, ms, [r for r in load(out) if r["config"] == name and r["silence_ms"] == ms]),
                  flush=True)
        del stt


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first = {r["id"]: r for r in rows if r["rep"] == 0}.values()
    res: dict[str, Any] = {
        "stt_p50": percentile([r["stt_ms"] for r in rows], 50),
        "stt_p95": percentile([r["stt_ms"] for r in rows], 95),
        "eos_p50": percentile([r["eos_wait_ms"] for r in rows], 50),
        "cut": sum(r["cut_early"] for r in first), "files": len(first),
    }
    for lang in ("de", "en"):
        rs = [r for r in first if r["lang"] == lang]
        res[f"wer_{lang}"] = wer([normalize(r["reference"], lang) for r in rs],
                                 [normalize(r["transcript"], lang) for r in rs])["wer"] if rs else float("nan")
        res[f"lang_ok_{lang}"] = f"{sum(r['language'] == lang for r in rs)}/{len(rs)}"
    return res


def summary_line(name: str, ms: int, rows: list[dict[str, Any]]) -> str:
    s = summarize(rows)
    return (f"{name:18s} eos {ms:4d} ms | STT p50 {s['stt_p50']:5.0f} / p95 {s['stt_p95']:5.0f} ms | "
            f"WER DE {s['wer_de']:.1%} EN {s['wer_en']:.1%} | lang DE {s['lang_ok_de']} EN {s['lang_ok_en']} | "
            f"cut {s['cut']}/{s['files']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--configs", nargs="*", default=["baseline"], choices=list(CONFIGS))
    ap.add_argument("--silence-ms", nargs="*", type=int, default=[500])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default="results/stt_sweep_raw.jsonl")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--summary", metavar="RAW", help="only print the summary of an existing raw file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.summary:
        rows = load(args.summary)
        for key in dict.fromkeys((r["config"], r["silence_ms"]) for r in rows):
            print(summary_line(*key, [r for r in rows if (r["config"], r["silence_ms"]) == key]))
        return
    run(args)


if __name__ == "__main__":
    main()

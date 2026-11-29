"""Compare first-audio time with and without sentence-level streaming.

Each file goes through VAD + STT once. The transcript is then answered by the LLM
several times in both modes, alternating which mode goes first:
* whole:    wait for the full answer, then synthesize it in one go (Day 4)
* streamed: speak each sentence as soon as it is complete (Day 5)

Times are measured from the moment the transcript is handed to the LLM, so the
STT time (identical in both modes) is left out. Results go to results/streaming.md.

Usage:
    python scripts/compare_streaming.py eval/samples --limit 5 --reps 3
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functions.tools import ShopFloor  # noqa: E402
from pipeline.llm import make_assistant  # noqa: E402
from pipeline.streaming import speak_stream, speak_whole  # noqa: E402
from pipeline.stt import SpeechToText, load_audio  # noqa: E402
from pipeline.timing import LatencyLog  # noqa: E402
from pipeline.tts import TextToSpeech  # noqa: E402
from pipeline.vad import VoiceActivityDetector  # noqa: E402
from scripts.transcribe_files import collect  # noqa: E402

MODES = {"whole": speak_whole, "streamed": speak_stream}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--stt-model", default="small")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--out", default="results/streaming.md")
    ap.add_argument("--log", default="results/streaming_raw.jsonl")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    # Spread the picks over both languages: de_01, en_01, de_02, en_02, ...
    files = collect(args.paths)
    de = [f for f in files if f.name.startswith("de")]
    en = [f for f in files if f.name.startswith("en")]
    files = [f for pair in zip(de, en) for f in pair][: args.limit]

    log = LatencyLog(args.log)
    vad, stt, tts = VoiceActivityDetector(), SpeechToText(args.stt_model), TextToSpeech()
    vad.warmup(), stt.warmup(), tts.warmup()
    assistant = make_assistant("ollama", args.llm_model, log=log)
    assistant.warmup()

    rows = []
    for f in files:
        seg = vad.trim(load_audio(f))
        tr = stt.transcribe(seg.audio)
        print(f"== {f.name} [{tr.language}] {tr.text}")
        runs: dict[str, list] = {m: [] for m in MODES}
        for rep in range(args.reps):
            order = list(MODES) if rep % 2 == 0 else list(reversed(MODES))
            for mode in order:
                assistant.shop = ShopFloor()
                assistant.reset()
                log.new_run()
                turn = MODES[mode](assistant.stream(tr.text, tr.language), tr.language, tts, log=log)
                runs[mode].append(turn)
                print(f"  {mode:8s} first token {turn.first_token_ms:6.0f} ms | first audio "
                      f"{turn.first_audio_ms or 0:6.0f} ms | done {turn.total_ms:6.0f} ms | "
                      f"{len(turn.sentences)} sent., {turn.audio_s:.1f} s audio")
                time.sleep(0.2)
        med = {m: statistics.median(t.first_audio_ms or 0 for t in runs[m]) for m in MODES}
        first_sentence = runs["streamed"][0].sentences[0] if runs["streamed"][0].sentences else ""
        rows.append({
            "file": f.name,
            "lang": tr.language,
            "whole": med["whole"],
            "streamed": med["streamed"],
            "token": statistics.median(t.first_token_ms or 0 for t in runs["streamed"]),
            "audio_s": statistics.median(t.audio_s for t in runs["whole"]),
            "first": first_sentence,
        })

    write_report(rows, args)


def write_report(rows: list[dict], args: argparse.Namespace) -> None:
    lines = [
        "# Streaming vs. whole-answer TTS: first audio",
        "",
        f"{len(rows)} files from `eval/samples`, {args.reps} runs per mode each (median shown), "
        "LLM `qwen2.5:3b` via Ollama on a GTX 1650, Piper on CPU. Times are in ms from the moment "
        "the transcript is handed to the LLM, so VAD and STT (the same in both modes) are not included.",
        "",
        "| File | Lang | LLM first token | First audio, whole | First audio, streamed | Saved | Answer length |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['file']} | {r['lang']} | {r['token']:.0f} | {r['whole']:.0f} | {r['streamed']:.0f} "
                     f"| {r['whole'] - r['streamed']:.0f} | {r['audio_s']:.1f} s |")
    w = statistics.median(r["whole"] for r in rows)
    s = statistics.median(r["streamed"] for r in rows)
    lines += [
        f"| **Median** | | | **{w:.0f}** | **{s:.0f}** | **{w - s:.0f}** | |",
        "",
        "First sentence spoken in streaming mode (first run):",
        "",
    ]
    lines += [f"- {r['file']}: \"{r['first']}\"" for r in rows]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

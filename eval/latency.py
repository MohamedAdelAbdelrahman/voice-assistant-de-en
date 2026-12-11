"""Run every test recording through the full pipeline N times and time each stage.

Each run simulates the live microphone path on a recorded file:

1. **End of speech.** The audio, followed by 1.5 s of silence (the microphone keeps
   listening), is fed to ``EndOfSpeechDetector`` in 32 ms frames. The wait between
   the last speech frame and the moment the end is declared (≈ ``silence_ms``) is
   audio time the user spends waiting, so it counts toward first audio.
2. **VAD trim** of the utterance (compute time).
3. **STT** with language detection.
4. **LLM + TTS**, streamed sentence by sentence (``speak_stream``): first LLM token,
   first audio ready, all audio synthesized.

``first_audio = eos_wait + vad_trim + stt + LLM/TTS first audio`` is the time from
"the speaker stopped talking" to "the first sentence can play": the 2.0 s target.

Interpreter items (Day 11) are translated instead (company glossary) and spoken in
the other language; every assistant turn records its route (tool, document,
general, safety_refusal, confirm). Every tool question is also answered once from its reference text with
the correct language, so function accuracy can be split into STT and LLM errors.

One JSON record per run goes to ``results/eval_raw.jsonl``; ``python -m eval.baseline``
turns it into ``results/baseline.md``.

Usage:
    python -m eval.latency --reps 3
    python -m eval.latency --ids de_01 en_01 --reps 1 --out results/eval_smoke.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from eval.wer import load

STAGES = ["eos_wait", "vad_trim", "stt", "llm_first_token", "first_audio", "total"]
TRAILING_SILENCE_S = 1.5


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def stage_ms(record: dict[str, Any]) -> dict[str, float]:
    """Per-stage times of one audio run, all counted from the end of speech except the
    first three (which are durations). LLM first token / first audio / total include
    everything before them."""
    pre = record["eos_wait_ms"] + record["vad_ms"] + record["stt_ms"]
    out = {"eos_wait": record["eos_wait_ms"], "vad_trim": record["vad_ms"], "stt": record["stt_ms"]}
    if record.get("first_token_ms") is not None:
        out["llm_first_token"] = pre + record["first_token_ms"]
    if record.get("first_audio_ms") is not None:
        out["first_audio"] = pre + record["first_audio_ms"]
        out["total"] = pre + record["spoken_ms"]
    return out


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """p50/p95 per stage over all audio runs, overall and per language, and per route.

    ``all``/``de``/``en`` are assistant turns, as in the Day 7 and Day 8 reports:
    interpreter turns add only their end-of-speech, VAD and STT times there. They get
    their own group ``interpreter``; assistant turns are also grouped as ``route:<route>``.
    """
    groups: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        if r.get("kind") != "audio":
            continue
        stages = stage_ms(r)
        interp = r.get("route") == "interpreter"
        for g in ("all", r["lang"]):
            for k, v in stages.items():
                if not interp or k in ("eos_wait", "vad_trim", "stt"):
                    groups.setdefault(g, {}).setdefault(k, []).append(v)
        if r.get("route"):
            g = "interpreter" if interp else f"route:{r['route']}"
            for k, v in stages.items():
                groups.setdefault(g, {}).setdefault(k, []).append(v)
    return {
        g: {k: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)}
            for k, v in sorted(stages.items(), key=lambda kv: STAGES.index(kv[0]))}
        for g, stages in groups.items()
    }


def _calls(turn: Any) -> list[dict[str, Any]]:
    return [{"name": c.name, "args": c.args, "result": c.result} for c in turn.tool_calls]


def run(args: argparse.Namespace) -> None:
    from functions.company import load_company
    from functions.tools import ShopFloor
    from pipeline.interpreter import Interpreter
    from pipeline.llm import make_assistant
    from pipeline.streaming import speak_stream
    from pipeline.stt import SAMPLE_RATE, SpeechToText, load_audio
    from pipeline.tts import TextToSpeech
    from pipeline.vad import EndOfSpeechDetector, VoiceActivityDetector

    items = load(args.dataset)
    if args.ids:
        items = [i for i in items if i["id"] in set(args.ids)]
    items = [i for i in items if Path(i["audio"]).exists() or print(f"missing {i['audio']}, skipped")]

    print("loading models ...", flush=True)
    vad = VoiceActivityDetector()
    eos = EndOfSpeechDetector(silence_ms=args.silence_ms, model=vad.model)
    stt = SpeechToText(args.stt_model, beam_size=args.beam_size)
    tts = TextToSpeech()
    assistant = make_assistant("ollama", args.llm_model)
    interpreter = Interpreter(model=assistant.model, glossary=load_company().glossary)
    vad.warmup(), stt.warmup(), tts.warmup(), assistant.warmup()
    if any(i["mode"] == "interpreter" for i in items):
        interpreter.warmup()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")
    config = {"stt_model": args.stt_model, "beam_size": args.beam_size, "silence_ms": args.silence_ms,
              "llm_model": assistant.model}

    def write(rec: dict[str, Any]) -> None:
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "config": config}, ensure_ascii=False) + "\n")

    def answer(text: str, lang: str, spoken: bool):
        assistant.shop = ShopFloor()  # create_ticket changes state; every run starts clean
        assistant.reset()
        if spoken:
            turn = speak_stream(assistant.stream(text, lang), lang, tts)
        else:
            turn = None
            for _ in assistant.stream(text, lang):
                pass
        return turn, assistant.last

    silence = np.zeros(int(TRAILING_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
    n_runs = args.reps * len(items)
    k = 0
    # Repetitions in the outer loop, so slow drift in machine load spreads over all files.
    for rep in range(args.reps):
        for item in items:
            k += 1
            audio = np.concatenate([load_audio(item["audio"]), silence])

            eos.reset()
            end = len(audio)
            for i in range(0, len(audio), 512):
                if eos.feed(audio[i : i + 512]):
                    end = min(len(audio), int(eos.detected_at_s * SAMPLE_RATE))
                    break
            if eos.ended:
                eos_wait = (eos.detected_at_s - eos.speech_end_s) * 1000
            else:  # no end found (shouldn't happen with the padding): count the whole tail
                eos_wait = TRAILING_SILENCE_S * 1000

            # Speech after the declared end means a pause cut the turn short (not timed).
            full = vad.trim(audio)
            cut_early = full.has_speech and full.end_s > end / SAMPLE_RATE

            t = time.perf_counter()
            seg = vad.trim(audio[:end])
            vad_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            tr = stt.transcribe(seg.audio)
            stt_ms = (time.perf_counter() - t) * 1000

            rec: dict[str, Any] = {
                "kind": "audio", "id": item["id"], "lang": item["lang"], "rep": rep,
                "reference": item["text"], "transcript": tr.text, "language": tr.language,
                "language_prob": tr.language_prob, "speech_s": seg.speech_s, "eos_found": eos.ended, "cut_early": bool(cut_early),
                "lost_speech_s": round(max(0.0, full.end_s - end / SAMPLE_RATE), 2) if cut_early else 0.0,
                "eos_wait_ms": round(eos_wait, 1), "vad_ms": round(vad_ms, 1), "stt_ms": round(stt_ms, 1),
            }
            if item["mode"] == "assistant":
                turn, result = answer(tr.text, tr.language, spoken=True)
                rec |= {
                    "first_token_ms": turn.first_token_ms, "first_audio_ms": turn.first_audio_ms,
                    "spoken_ms": turn.total_ms, "audio_out_s": turn.audio_s,
                    "requests": result.requests, "prefetched": result.prefetched, "route": result.route,
                    "tool_calls": _calls(result), "answer": turn.text.strip(), "error": result.error,
                }
            elif item["mode"] == "interpreter":
                target = interpreter.target(tr.language)
                turn = speak_stream(interpreter.stream(tr.text, tr.language), target, tts)
                r = interpreter.last
                rec |= {
                    "first_token_ms": turn.first_token_ms, "first_audio_ms": turn.first_audio_ms,
                    "spoken_ms": turn.total_ms, "audio_out_s": turn.audio_s, "requests": r.requests,
                    "route": "interpreter", "target": target, "translation": turn.text.strip(),
                    "glossary_terms": [list(t) for t in interpreter.last_terms], "tool_calls": [],
                    "answer": turn.text.strip(), "error": r.error,
                }
            write(rec)
            fa = rec.get("first_audio_ms")
            first_audio = f"{stage_ms(rec)['first_audio']:6.0f} ms" if fa is not None else "     -"
            print(f"[{k:3d}/{n_runs}] {item['id']} [{tr.language}]{' CUT' if cut_early else ''} stt {stt_ms:5.0f} | first audio {first_audio}"
                  f" | {[c['name'] for c in rec.get('tool_calls', [])]} | {tr.text}", flush=True)

    # LLM only, from the reference text: what the LLM gets right when STT is perfect.
    for item in items:
        if item["route"] != "tool":
            continue
        for rep in range(args.text_reps):
            _, result = answer(item["text"], item["lang"], spoken=False)
            write({"kind": "text", "id": item["id"], "lang": item["lang"], "rep": rep,
                   "language": item["lang"], "first_token_ms": result.first_token_ms,
                   "llm_ms": result.total_ms, "tool_calls": _calls(result), "answer": result.text.strip(),
                   "error": result.error})
            print(f"[text] {item['id']} {[c.name for c in result.tool_calls]}", flush=True)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--text-reps", type=int, default=1)
    ap.add_argument("--stt-model", default="small")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--silence-ms", type=int, default=1000)
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--out", default="results/eval_raw.jsonl")
    ap.add_argument("--summary", action="store_true", help="only print p50/p95 of an existing raw file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.summary:
        run(args)
    for group, stages in summarize(load(args.out)).items():
        print(group + ": " + " | ".join(f"{k} p50 {v['p50']:.0f} / p95 {v['p95']:.0f} ms" for k, v in stages.items()))


if __name__ == "__main__":
    main()

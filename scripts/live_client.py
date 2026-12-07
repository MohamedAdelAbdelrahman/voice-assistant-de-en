"""Drive the running live app (server/app.py) with WAV files instead of a microphone.

Each file is sent like a push-to-talk utterance (button released at the end of the
file). Prints the transcript, tool calls, answer and timings, and can answer a
confirmation question. Start the server first: ``python -m server.app``.

    python scripts/live_client.py eval/audio/de/01.wav eval/audio/en/13.wav
    python scripts/live_client.py eval/audio/en/13.wav --confirm yes
    python scripts/live_client.py eval/audio/de/11.wav ja.wav          # answer the question by voice
    python scripts/live_client.py --text "Create a ticket for machine 7, coolant leak" --lang en --confirm no
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.stt import load_audio  # noqa: E402


def turn(ws, payload, label: str) -> dict:
    """Send one utterance (bytes) or control message (dict); print events until 'done'."""
    ws.send(payload if isinstance(payload, bytes) else json.dumps(payload))
    answer, audio_s, confirm, done = "", 0.0, None, {}
    while True:
        msg = ws.recv()
        if isinstance(msg, bytes):
            continue
        ev = json.loads(msg)
        kind = ev["type"]
        if kind == "transcript":
            print(f"== {label}\n  heard   [{ev['language']}] {ev['text']}")
        elif kind == "delta":
            answer += ev["text"]
        elif kind == "audio":
            audio_s += ev["duration_s"]
        elif kind == "tool":
            print(f"  tool    {ev['name']}({json.dumps(ev['args'], ensure_ascii=False)})"
                  + (" -> waiting for confirmation" if ev["pending"] else "" if ev["ok"] else " -> ERROR"))
        elif kind == "confirm_request":
            confirm = ev
        elif kind == "say":
            print(f"  says    {ev['text']}")
        elif kind in ("action", "action_cancelled", "no_speech", "error"):
            print(f"  {kind:7} {json.dumps({k: v for k, v in ev.items() if k != 'type'}, ensure_ascii=False)[:160]}")
            if kind == "no_speech":
                return {}
        elif kind == "done":
            done = ev
            break
    if answer:
        print(f"  answer  {answer.strip()}")
    t = lambda k: f"{done[k] / 1000:.2f} s" if done.get(k) is not None else "-"  # noqa: E731
    print(f"  timing  STT {t('stt_ms')} | first token {t('first_token_ms')} | first audio {t('first_audio_ms')}"
          f" | {audio_s:.1f} s of speech\n")
    return {"confirm": confirm, **done}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--text", help="typed question instead of audio")
    ap.add_argument("--lang", default="de", help="language of --text")
    ap.add_argument("--confirm", choices=["yes", "no"], help="answer a confirmation question with a button press")
    ap.add_argument("--mode", choices=["assistant", "interpreter"], default="assistant")
    ap.add_argument("--reset-each", action="store_true", help="new conversation per file (default: one conversation)")
    ap.add_argument("--out", help="append one JSON line per turn (file, timings) to this file")
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    with connect(args.url, max_size=None) as ws:
        ws.recv()  # initial ticket list
        if args.mode != "assistant":
            ws.send(json.dumps({"type": "mode", "mode": args.mode}))
            ws.recv()
        inputs = [(f, f) for f in args.files] + ([(None, args.text)] if args.text else [])
        for i, (path, label) in enumerate(inputs):
            if i == 0 or args.reset_each:
                ws.send(json.dumps({"type": "reset"}))
                while json.loads(ws.recv())["type"] != "reset":
                    pass
            if path:
                pcm = (np.clip(load_audio(path), -1, 1) * 32767).astype(np.int16).tobytes()
                result = turn(ws, pcm, Path(path).as_posix())
                if args.out and result:
                    with open(args.out, "a", encoding="utf-8") as f:
                        keep = ("stt_ms", "first_token_ms", "first_audio_ms", "llm_ms", "requests", "error")
                        f.write(json.dumps({"file": Path(path).as_posix(), "mode": args.mode,
                                            **{k: result.get(k) for k in keep}}) + "\n")
            else:
                result = turn(ws, {"type": "text", "text": args.text, "language": args.lang}, f"typed: {label}")
            if result.get("confirm") and args.confirm:
                turn(ws, {"type": "confirm", "yes": args.confirm == "yes"}, f"button: {args.confirm}")


if __name__ == "__main__":
    main()

"""Record the eval sentences from ``eval/dataset.jsonl`` with the microphone.

For each sentence: press Enter, speak, press Enter again. Then keep it (Enter),
listen to it (p), record it again (r) or stop (q). Files go to the item's
``audio`` path as 16 kHz mono 16-bit WAV. Existing files are skipped, so you
can stop and continue later.

Needs ``sounddevice`` (pip install sounddevice), not part of requirements.txt.

Usage:  python scripts/record_eval.py               all 60, German first
        python scripts/record_eval.py --lang en     only English
        python scripts/record_eval.py --only de_07 en_12 --redo
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval" / "dataset.jsonl"
SR = 16000

HINT = {
    "interpreter": "  (interpreter item: say it as if talking to a colleague)",
    "general": "",
    "out_of_scope": "",
    "tool": "",
}


def record(sd) -> np.ndarray:
    chunks: list[np.ndarray] = []
    with sd.InputStream(samplerate=SR, channels=1, dtype="int16", callback=lambda d, *_: chunks.append(d.copy())):
        input("  recording... press Enter when done ")
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.int16)


def save(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(audio.tobytes())


def check(audio: np.ndarray) -> str:
    secs = len(audio) / SR
    peak = int(np.abs(audio.astype(np.int32)).max()) if len(audio) else 0
    msg = f"  {secs:.1f} s, peak {100 * peak / 32767:.0f} %"
    if peak < 1000:
        msg += "  <- very quiet: is the microphone muted or blocked in Windows privacy settings?"
    elif peak >= 32000:
        msg += "  <- clipped: move the microphone away a little"
    if secs < 0.8:
        msg += "  <- very short"
    return msg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["de", "en"])
    ap.add_argument("--only", nargs="+", metavar="ID", help="item IDs, e.g. de_07")
    ap.add_argument("--redo", action="store_true", help="record again even if the file exists")
    args = ap.parse_args()
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("needs sounddevice: pip install sounddevice")

    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if (not args.lang or r["lang"] == args.lang) and (not args.only or r["id"] in args.only)]
    todo = [r for r in rows if args.redo or not (ROOT / r["audio"]).exists()]
    print(f"microphone: {sd.query_devices(kind='input')['name']}")
    print(f"{len(todo)} of {len(rows)} sentences to record. Speak normally, as on the shop floor.\n")

    for n, r in enumerate(todo, 1):
        path = ROOT / r["audio"]
        print(f"[{n}/{len(todo)}] {r['id']} ({r['lang'].upper()}){HINT[r['route']]}")
        print(f"  >> {r['text']}")
        input("  press Enter and speak ")
        while True:
            audio = record(sd)
            print(check(audio))
            choice = input("  Enter = keep, p = play, r = again, q = quit: ").strip().lower()
            while choice == "p":
                sd.play(audio, SR)
                sd.wait()
                choice = input("  Enter = keep, p = play, r = again, q = quit: ").strip().lower()
            if choice == "r":
                input("  press Enter and speak ")
                continue
            if choice == "q":
                print("stopped; recorded files are kept, run again to continue")
                return
            save(path, audio)
            print(f"  saved {path.relative_to(ROOT)}\n")
            break
    print("done")


if __name__ == "__main__":
    main()

"""Live push-to-talk app: FastAPI + WebSocket + one static page.

    python -m server.app                 # http://127.0.0.1:8000, local LLM via Ollama
    python -m server.app --llm claude    # Claude API backend (key in .env)

All models (Silero VAD, faster-whisper, Piper DE + EN, the LLM) are loaded and
warmed up once at startup, before the server accepts connections.

WebSocket protocol (``/ws``):
* browser -> server, binary: one utterance as 16-bit PCM, 16 kHz mono (sent when
  the talk button is released)
* browser -> server, JSON: ``{"type": "text", "text", "language"}``,
  ``{"type": "confirm", "yes": bool}``, ``{"type": "mode", "mode"}``, ``{"type": "reset"}``
* server -> browser, JSON: the events of ``server.session.VoiceSession``
* server -> browser, binary: one WAV per spoken sentence, played in order

The models are shared and not thread-safe, so turns run one at a time (a lock);
this is a single-user local demo, not a multi-user service.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from functions.company import load_company  # noqa: E402
from functions.tools import ShopFloor  # noqa: E402
from server.session import VoiceSession  # noqa: E402

STATIC = Path(__file__).parent / "static"
MAX_UTTERANCE_S = 30


class Models:
    """Everything that is loaded once per process."""

    def __init__(self, args: argparse.Namespace) -> None:
        from pipeline.interpreter import Interpreter
        from pipeline.llm import make_assistant
        from pipeline.stt import SpeechToText
        from pipeline.timing import LatencyLog
        from pipeline.tts import TextToSpeech
        from pipeline.vad import VoiceActivityDetector

        t0 = time.perf_counter()
        self.args = args
        self.company = load_company(args.company)
        self.log = LatencyLog(args.log)
        self.vad = VoiceActivityDetector()
        self.vad.warmup()
        self.stt = SpeechToText(args.stt_model, initial_prompt=self.company.stt_prompts())
        self.stt.warmup()
        self.tts = TextToSpeech()
        self.tts.warmup()
        # Shared: a ticket created in one tab shows up in the others.
        self.shop = ShopFloor.for_company(self.company)
        self._make_assistant = lambda: make_assistant(args.llm, args.llm_model, shop=self.shop, log=self.log)
        warm = self._make_assistant()
        warm.warmup()
        if warm.last.error:
            raise SystemExit(f"LLM warm-up failed: {warm.last.error}")
        self.interpreter = Interpreter(glossary=self.company.glossary) if args.llm == "ollama" else None
        self.lock = threading.Lock()
        self.startup_s = round(time.perf_counter() - t0, 1)
        print(f"models loaded and warmed up in {self.startup_s} s", flush=True)

    def session(self) -> VoiceSession:
        return VoiceSession(self.vad, self.stt, self.tts, self._make_assistant(), self.interpreter, self.log)


def create_app(models: Models) -> FastAPI:
    app = FastAPI(title="Voice assistant DE/EN")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        a, c = models.args, models.company
        docs = models.shop.knowledge.documents if "ask_knowledge" in models.shop.tools else {}
        return {"llm": a.llm, "llm_model": a.llm_model or "default", "stt_model": a.stt_model,
                "startup_s": models.startup_s, "interpreter": models.interpreter is not None,
                "company": c.name, "assistant_name": c.assistant_name, "tools": list(models.shop.tools),
                "documents": docs}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        loop = asyncio.get_running_loop()
        out: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        session = models.session()

        def emit(event: dict[str, Any]) -> None:  # called from the worker thread
            loop.call_soon_threadsafe(out.put_nowait, event)

        async def sender() -> None:
            try:
                while (event := await out.get()) is not None:
                    if event.get("type") == "audio":
                        await socket.send_json({k: v for k, v in event.items() if k != "wav"})
                        await socket.send_bytes(event["wav"])
                    else:
                        await socket.send_json(event)
            except (WebSocketDisconnect, RuntimeError):
                pass  # browser closed the tab mid-answer

        def run(fn, *args) -> None:
            with models.lock:
                try:
                    fn(*args, emit)
                except Exception as e:  # keep the socket alive and show the error
                    emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                    emit({"type": "done"})

        send_task = asyncio.create_task(sender())
        emit({"type": "tickets", "tickets": models.shop.recent_tickets(5)})
        try:
            while True:
                msg = await socket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                kind = None
                if msg.get("bytes") is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.int16)[: MAX_UTTERANCE_S * 16_000]
                    audio = pcm.astype(np.float32) / 32768.0
                    await asyncio.to_thread(run, session.handle_audio, audio)
                elif msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    kind = data.get("type")
                    if kind == "text" and str(data.get("text", "")).strip():
                        await asyncio.to_thread(run, session.handle_text, data["text"].strip(), data.get("language", "en"))
                    elif kind == "confirm":
                        await asyncio.to_thread(run, session.resolve, bool(data.get("yes")))
                    elif kind == "mode":
                        session.set_mode(str(data.get("mode")), emit)
                    elif kind == "reset":
                        session.reset(emit)
                    else:
                        emit({"type": "error", "message": f"unknown message {kind!r}"})
                if msg.get("bytes") is not None or kind in ("text", "confirm"):
                    emit({"type": "tickets", "tickets": models.shop.recent_tickets(5)})
        except WebSocketDisconnect:
            pass
        finally:
            out.put_nowait(None)
            await send_task

    return app


def main() -> None:
    from scripts.run_file import load_dotenv

    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--stt-model", default="small")
    ap.add_argument("--company", default=None, help="folder name in companies/ (default: $COMPANY or muster_metall)")
    ap.add_argument("--llm", default="ollama", choices=["ollama", "claude"])
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--log", default="results/live_raw.jsonl", help="per-stage latency records of live turns")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import uvicorn

    models = Models(args)
    print(f"open http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(models), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

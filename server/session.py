"""One live conversation: push-to-talk audio in, events and spoken sentences out.

    audio (one utterance, released button)
      -> VAD trim -> STT (DE/EN)
      -> mode "assistant":   pending confirmation?  yes/no -> run or drop the action
                             otherwise LLM + tools -> sentence streaming -> Piper
      -> mode "interpreter": LLM translation (company glossary) -> Piper in the other language
      -> in both modes, a short spoken command ("Dolmetscher-Modus", "assistant mode")
         switches the mode without an LLM call

The session knows nothing about WebSockets. It reports everything through
``emit(event)``: JSON-able dicts, plus ``{"type": "audio", "wav": bytes}`` for each
spoken sentence. ``server/app.py`` forwards them to the browser; the tests collect
them in a list.

Latency: with push-to-talk the turn ends when the button is released, so the
1 s end-of-speech wait of the hands-free pipeline (Day 8) is gone. The clock
for ``first_audio_ms`` starts when the audio arrives.
"""
from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from pipeline.confirm import action_cancelled, action_done, confirmation_question, parse_yes_no
from pipeline.interpreter import MODE_REPLY, mode_command
from pipeline.llm import LANG_NAMES, ToolCall
from pipeline.streaming import speak_stream
from pipeline.timing import LatencyLog
from pipeline.tts import Speech

Emit = Callable[[dict[str, Any]], None]
MODES = ("assistant", "interpreter")
MIN_SPEECH_S = 0.25  # shorter than this after VAD: a click or a cough, not a question


def wav_bytes(speech: Speech) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(speech.sample_rate)
        w.writeframes(speech.audio.tobytes())
    return buf.getvalue()


class EmitSink:
    """Audio sink for ``speak_stream``: every sentence goes out as soon as it is synthesized."""

    def __init__(self, emit: Emit) -> None:
        self.emit = emit

    def write(self, speech: Speech) -> None:
        if len(speech.audio):
            self.emit({"type": "audio", "wav": wav_bytes(speech), "language": speech.language,
                       "duration_s": round(speech.duration_s, 2)})

    def close(self) -> None:
        pass


@dataclass
class Pending:
    call: ToolCall
    language: str
    question: str


class VoiceSession:
    def __init__(
        self,
        vad: Any,
        stt: Any,
        tts: Any,
        assistant: Any,
        interpreter: Any | None = None,
        log: LatencyLog | None = None,
        mode: str = "assistant",
        keep_turns: int = 3,  # earlier turns are dropped so the prompt fits num_ctx (3072 on the GPU)
    ) -> None:
        self.vad, self.stt, self.tts = vad, stt, tts
        self.assistant = assistant
        self.interpreter = interpreter
        self.log = log or LatencyLog()
        self.mode = mode
        self.keep_turns = keep_turns
        self.pending: Pending | None = None
        self._turn_starts: list[int] = []
        # Confirmation guard: data-changing tools are deferred and asked about by the app.
        self.assistant.confirm = lambda name, args: None

    # --- controls ----------------------------------------------------------
    def set_mode(self, mode: str, emit: Emit) -> None:
        if mode not in MODES:
            emit({"type": "error", "message": f"unknown mode {mode!r}"})
            return
        self.mode = mode
        self._clear_pending(emit, reason="mode")
        emit({"type": "mode", "mode": mode})

    def reset(self, emit: Emit) -> None:
        self._clear_pending(emit, reason="reset")
        self.assistant.reset()
        self._turn_starts = []
        emit({"type": "reset"})

    # --- input -------------------------------------------------------------
    def handle_audio(self, audio: np.ndarray, emit: Emit) -> None:
        """One push-to-talk utterance (16 kHz mono float32)."""
        t0 = time.perf_counter()
        self.log.new_run()
        with self.log.stage("vad", source="live") as out:
            seg = self.vad.trim(audio)
            out["speech_s"] = seg.speech_s
        if not seg.has_speech or seg.speech_s < MIN_SPEECH_S:
            emit({"type": "no_speech", "audio_s": round(len(audio) / 16_000, 2)})
            return
        with self.log.stage("stt", source="live") as out:
            tr = self.stt.transcribe(seg.audio)
            out["language"] = tr.language
        stt_ms = round((time.perf_counter() - t0) * 1000, 1)
        if not tr.text.strip():
            emit({"type": "no_speech", "audio_s": round(len(audio) / 16_000, 2)})
            return
        emit({"type": "transcript", "text": tr.text, "language": tr.language,
              "language_prob": tr.language_prob, "stt_ms": stt_ms})
        self._respond(tr.text, tr.language, emit, t0, stt_ms)

    def handle_text(self, text: str, language: str, emit: Emit) -> None:
        """Typed input (no microphone, or for testing): same path without VAD and STT."""
        t0 = time.perf_counter()
        self.log.new_run()
        lang = language if language in LANG_NAMES else "en"
        emit({"type": "transcript", "text": text, "language": lang, "typed": True})
        self._respond(text, lang, emit, t0, None)

    def resolve(self, yes: bool, emit: Emit, t0: float | None = None, stt_ms: float | None = None) -> None:
        """Confirm or cancel the pending action (button in the UI, or a spoken yes/no)."""
        p = self.pending
        if p is None:
            emit({"type": "error", "message": "nothing to confirm"})
            emit({"type": "done"})
            return
        t0 = t0 or time.perf_counter()
        self.pending = None
        if yes:
            out = self.assistant.shop.call(p.call.name, p.call.args)
            reply = action_done(p.call.name, out, p.language)
            emit({"type": "action", "name": p.call.name, "args": p.call.args, "result": out,
                  "ok": "error" not in out})
        else:
            reply = action_cancelled(p.language)
            emit({"type": "action_cancelled", "name": p.call.name, "args": p.call.args})
        # Tell the LLM what happened, so a follow-up ("which number was it?") makes sense.
        self.assistant.history += [{"role": "user", "content": "Ja." if yes and p.language == "de" else
                                    "Yes." if yes else "Nein." if p.language == "de" else "No."},
                                   {"role": "assistant", "content": reply}]
        first_audio = self._speak_fixed(reply, p.language, emit, t0)
        emit({"type": "done", "stt_ms": stt_ms, "first_audio_ms": first_audio})

    # --- internals ---------------------------------------------------------
    def _respond(self, text: str, lang: str, emit: Emit, t0: float, stt_ms: float | None) -> None:
        command = mode_command(text) if self.interpreter is not None else None
        if command:
            self.set_mode(command, emit)
            first_audio = self._speak_fixed(MODE_REPLY[command][lang if lang in ("de", "en") else "en"], lang, emit, t0)
            emit({"type": "done", "stt_ms": stt_ms, "first_audio_ms": first_audio, "route": "mode"})
            return
        if self.mode == "interpreter" and self.interpreter is not None:
            self._interpret(text, lang, emit, t0, stt_ms)
            return

        if self.pending:
            answer = parse_yes_no(text)
            if answer is not None:
                self.resolve(answer, emit, t0, stt_ms)
                return
            # Anything else is a new request: the open question is dropped, nothing is created.
            self._clear_pending(emit, reason="new_request")

        self._trim_history()
        self._turn_starts.append(len(self.assistant.history))
        deltas = self.assistant.stream(text, lang)
        start = time.perf_counter()
        spoken = speak_stream(deltas, lang, self.tts, EmitSink(emit), self.log,
                              on_delta=lambda d: emit({"type": "delta", "text": d}))
        turn = self.assistant.last
        for c in turn.tool_calls:
            emit({"type": "tool", "name": c.name, "args": c.args, "ok": c.ok,
                  "pending": c is turn.pending, "ms": c.ms,
                  **({"sources": [s["source"] for s in c.result.get("sections", [])]}
                     if c.name == "ask_knowledge" else {})})
        first_audio = self._since(t0, spoken.first_audio_ms, spoken_start=start)

        if turn.pending:
            question = confirmation_question(turn.pending.name, turn.pending.args, lang)
            self.pending = Pending(turn.pending, lang, question)
            emit({"type": "confirm_request", "name": turn.pending.name, "args": turn.pending.args,
                  "question": question})
            fa = self._speak_fixed(question, lang, emit, t0)
            first_audio = first_audio or fa

        emit({"type": "done", "stt_ms": stt_ms,
              "first_token_ms": self._since(t0, turn.first_token_ms, spoken_start=start),
              "first_audio_ms": first_audio, "llm_ms": turn.total_ms, "requests": turn.requests,
              "route": turn.route, "error": turn.error})

    def _interpret(self, text: str, lang: str, emit: Emit, t0: float, stt_ms: float | None) -> None:
        target = self.interpreter.target(lang)
        emit({"type": "translating", "source": lang, "target": target})
        start = time.perf_counter()
        spoken = speak_stream(self.interpreter.stream(text, lang), target, self.tts, EmitSink(emit), self.log,
                              on_delta=lambda d: emit({"type": "delta", "text": d}))
        r = self.interpreter.last
        terms = getattr(self.interpreter, "last_terms", [])
        if terms:
            emit({"type": "glossary", "terms": [{"source": a, "target": b} for a, b in terms]})
        emit({"type": "done", "stt_ms": stt_ms, "first_token_ms": self._since(t0, r.first_token_ms, spoken_start=start),
              "first_audio_ms": self._since(t0, spoken.first_audio_ms, spoken_start=start),
              "llm_ms": r.total_ms, "requests": r.requests, "route": "interpreter", "error": r.error})

    def _speak_fixed(self, text: str, lang: str, emit: Emit, t0: float) -> float | None:
        """Speak an app-written sentence (confirmation question, result) like an LLM answer."""
        emit({"type": "say", "text": text})
        start = time.perf_counter()
        spoken = speak_stream(iter([text]), lang, self.tts, EmitSink(emit), self.log)
        return self._since(t0, spoken.first_audio_ms, spoken_start=start)

    @staticmethod
    def _since(t0: float, ms_from_start: float | None, spoken_start: float) -> float | None:
        """Convert a ``speak_stream`` time (ms since it started) to ms since the turn started."""
        if ms_from_start is None:
            return None
        return round((spoken_start - t0) * 1000 + ms_from_start, 1)

    def _clear_pending(self, emit: Emit, reason: str) -> None:
        """Drop an unanswered confirmation question: nothing is created."""
        if self.pending:
            p, self.pending = self.pending, None
            emit({"type": "action_cancelled", "name": p.call.name, "args": p.call.args, "reason": reason})
            # The history ends with "awaiting confirmation"; close it so the LLM doesn't
            # think the ticket is still waiting (or was created).
            self.assistant.history.append({"role": "assistant", "content": action_cancelled(p.language)})

    def _trim_history(self) -> None:
        """Keep the last ``keep_turns`` turns. Ollama silently cuts the *start* of a prompt
        that is longer than num_ctx, which would remove the system prompt and tools."""
        if len(self._turn_starts) >= self.keep_turns:
            cut = self._turn_starts[-(self.keep_turns - 1)] if self.keep_turns > 1 else len(self.assistant.history)
            del self.assistant.history[:cut]
            self._turn_starts = [s - cut for s in self._turn_starts if s >= cut]

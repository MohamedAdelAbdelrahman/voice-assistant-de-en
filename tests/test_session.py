"""Live session flow with fake models (no microphone, no Ollama, runs in CI)."""
from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from pipeline.llm import TurnResult
from pipeline.stt import Transcript
from pipeline.tts import TextToSpeech
from pipeline.vad import VadResult
from server.session import VoiceSession
from tests.test_llm_ollama import chunks, make as make_ollama
from tests.test_tts import FakeVoice

TICKET = {"machine_id": 4, "description": "Spindel überhitzt", "priority": "high"}
AUDIO = np.zeros(16_000, dtype=np.float32)


class FakeVAD:
    def __init__(self, speech_s=1.0):
        self.speech_s = speech_s

    def trim(self, audio):
        return VadResult(audio, 0.0, self.speech_s, len(audio) / 16_000)


class FakeSTT:
    def __init__(self, *said):
        self.said = list(said)

    def transcribe(self, audio):
        text, lang = self.said.pop(0)
        return Transcript(text, lang, 0.9, len(audio) / 16_000)


class FakeInterpreter:
    def __init__(self):
        self.last = TurnResult()

    @staticmethod
    def target(lang):
        return {"de": "en", "en": "de"}[lang]

    def stream(self, text, lang):
        self.last = TurnResult(text="Line 2 is running.", requests=1, first_token_ms=5.0)
        yield "Line 2 is running."


def session(script, *said, speech_s=1.0):
    assistant, client = make_ollama(script)
    tts = TextToSpeech(loader=lambda name, d: FakeVoice())
    s = VoiceSession(FakeVAD(speech_s), FakeSTT(*said), tts, assistant, FakeInterpreter())
    return s, client


def run(fn, *args):
    events = []
    fn(*args, events.append)
    return events


def kinds(events):
    return [e["type"] for e in events]


def test_question_is_answered_and_spoken():
    s, _ = session([chunks(tool_calls=[("get_line_status", {"line_id": 2})]), chunks("Linie 2 läuft. Keine Alarme.")],
                   ("Wie läuft Linie 2?", "de"))
    ev = run(s.handle_audio, AUDIO)
    assert ev[0] == {"type": "transcript", "text": "Wie läuft Linie 2?", "language": "de",
                     "language_prob": 0.9, "stt_ms": ev[0]["stt_ms"]}
    assert "".join(e["text"] for e in ev if e["type"] == "delta") == "Linie 2 läuft. Keine Alarme."
    audio = [e for e in ev if e["type"] == "audio"]
    assert len(audio) == 2  # one WAV per sentence
    with wave.open(io.BytesIO(audio[0]["wav"])) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getnframes() > 0
    tool = next(e for e in ev if e["type"] == "tool")
    assert tool["name"] == "get_line_status" and tool["ok"] and not tool["pending"]
    done = ev[-1]
    assert done["type"] == "done" and done["first_audio_ms"] >= done["stt_ms"] and done["error"] is None


def test_ticket_needs_a_spoken_yes():
    s, client = session([chunks(tool_calls=[("create_ticket", TICKET)])],
                        ("Ticket für Maschine 4, Spindel überhitzt.", "de"), ("Ja, bitte.", "de"))
    before = len(s.assistant.shop.data["tickets"])
    ev = run(s.handle_audio, AUDIO)
    ask = next(e for e in ev if e["type"] == "confirm_request")
    assert ask["question"] == "Soll ich das Ticket anlegen? Maschine 4, Priorität hoch: Spindel überhitzt."
    assert {"type": "say", "text": ask["question"]} in ev and "audio" in kinds(ev)  # spoken, not only shown
    assert ev[-1]["first_audio_ms"] is not None
    assert len(s.assistant.shop.data["tickets"]) == before and s.pending

    ev = run(s.handle_audio, AUDIO)  # "Ja, bitte." -> no LLM request at all
    assert len(client.requests) == 1
    action = next(e for e in ev if e["type"] == "action")
    assert action["ok"] and action["result"]["ticket"]["priority"] == "high"
    assert len(s.assistant.shop.data["tickets"]) == before + 1 and s.pending is None
    assert {"type": "say", "text": "Ticket 43 für Maschine 4 ist angelegt."} in ev
    assert s.assistant.history[-1] == {"role": "assistant", "content": "Ticket 43 für Maschine 4 ist angelegt."}


def test_spoken_no_and_button_cancel():
    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])], ("Ticket bitte", "de"), ("Nein.", "de"))
    before = len(s.assistant.shop.data["tickets"])
    run(s.handle_audio, AUDIO)
    ev = run(s.handle_audio, AUDIO)
    assert "action_cancelled" in kinds(ev) and {"type": "say", "text": "Okay, ich lege kein Ticket an."} in ev
    assert len(s.assistant.shop.data["tickets"]) == before

    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])], ("ticket", "en"))
    run(s.handle_audio, AUDIO)
    ev = run(s.resolve, False)
    assert {"type": "say", "text": "Okay, no ticket was created."} in ev and s.pending is None


def test_button_confirm():
    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])], ("ticket", "en"))
    before = len(s.assistant.shop.data["tickets"])
    run(s.handle_audio, AUDIO)
    ev = run(s.resolve, True)
    assert next(e for e in ev if e["type"] == "action")["ok"]
    assert len(s.assistant.shop.data["tickets"]) == before + 1


def test_new_question_drops_the_pending_ticket():
    s, client = session([chunks(tool_calls=[("create_ticket", TICKET)]),
                         chunks(tool_calls=[("get_line_status", {"line_id": 2})]), chunks("Line 2 is running.")],
                        ("ticket for machine 4", "en"), ("What about line 2?", "en"))
    before = len(s.assistant.shop.data["tickets"])
    run(s.handle_audio, AUDIO)
    ev = run(s.handle_audio, AUDIO)
    cancelled = next(e for e in ev if e["type"] == "action_cancelled")
    assert cancelled["reason"] == "new_request"
    assert len(s.assistant.shop.data["tickets"]) == before and s.pending is None
    # The LLM sees the ticket closed before the new question.
    msgs = client.requests[1]["messages"]
    i = next(i for i, m in enumerate(msgs) if m.get("content") == "What about line 2?")
    assert msgs[i - 1] == {"role": "assistant", "content": "Okay, no ticket was created."}


def test_no_speech_and_short_noise():
    s, _ = session([], speech_s=0.0)
    assert kinds(run(s.handle_audio, AUDIO)) == ["no_speech"]
    s, _ = session([], speech_s=0.1)  # a click
    assert kinds(run(s.handle_audio, AUDIO)) == ["no_speech"]
    s, _ = session([], ("", "de"))
    assert kinds(run(s.handle_audio, AUDIO)) == ["no_speech"]


def test_interpreter_mode_speaks_the_other_language():
    s, client = session([], ("Linie 2 läuft.", "de"))
    assert kinds(run(s.set_mode, "interpreter")) == ["mode"]
    ev = run(s.handle_audio, AUDIO)
    assert {"type": "translating", "source": "de", "target": "en"} in ev
    assert next(e for e in ev if e["type"] == "audio")["language"] == "en"
    assert client.requests == []  # the assistant is not involved
    assert kinds(run(s.set_mode, "chat")) == ["error"]
    assert next(e for e in ev if e["type"] == "done")["route"] == "interpreter"


def test_mode_switch_by_voice_without_llm():
    s, client = session([], ("Dolmetscher-Modus, bitte.", "de"), ("Linie 2 läuft.", "de"), ("Assistant mode.", "en"))
    ev = run(s.handle_audio, AUDIO)
    assert {"type": "mode", "mode": "interpreter"} in ev and s.mode == "interpreter"
    assert any(e["type"] == "say" and e["text"].startswith("Dolmetscher-Modus") for e in ev)
    assert ev[-1]["type"] == "done" and ev[-1]["route"] == "mode"
    assert any(e["type"] == "translating" for e in run(s.handle_audio, AUDIO))
    ev = run(s.handle_audio, AUDIO)
    assert s.mode == "assistant" and any(e["type"] == "say" and e["text"].startswith("Assistant mode") for e in ev)
    assert client.requests == []


def test_voice_switch_drops_a_pending_ticket():
    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])],
                   ("Ticket für Maschine 4, Spindel überhitzt, hoch.", "de"), ("Interpreter mode", "en"))
    before = len(s.assistant.shop.recent_tickets(100))
    run(s.handle_audio, AUDIO)
    assert s.pending
    ev = run(s.handle_audio, AUDIO)
    assert s.pending is None and s.mode == "interpreter"
    assert any(e["type"] == "action_cancelled" for e in ev)
    assert len(s.assistant.shop.recent_tickets(100)) == before  # nothing created


def test_typed_text_and_reset():
    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])])
    ev = run(s.handle_text, "ticket for machine 4", "en")
    assert ev[0]["typed"] and s.pending
    ev = run(s.reset)
    assert kinds(ev) == ["action_cancelled", "reset"] and s.assistant.history == [] and s.pending is None


def test_history_keeps_only_the_last_turns():
    answers = []
    for i in range(5):
        answers += [chunks(f"Antwort {i}.")]
    s, client = session(answers)
    s.keep_turns = 2
    for i in range(5):
        run(s.handle_text, f"Frage {i}", "de")
    users = [m["content"] for m in client.requests[-1]["messages"] if m["content"].startswith("Frage")]
    assert users == ["Frage 3", "Frage 4"]


def test_websocket_round_trip():
    """The FastAPI app with a fake session behind it: audio in, events and WAVs out."""
    import json
    import threading
    from types import SimpleNamespace as NS

    from fastapi.testclient import TestClient

    from functions.tools import ShopFloor
    from server.app import create_app

    s, _ = session([chunks(tool_calls=[("create_ticket", TICKET)])], ("ticket for machine 4", "en"))
    models = NS(session=lambda: s, lock=threading.Lock(), shop=s.assistant.shop, company=s.assistant.shop.company,
                args=NS(llm="ollama", llm_model=None, stt_model="small"), startup_s=1.0, interpreter=None)
    client = TestClient(create_app(models))
    info = client.get("/api/info").json()
    assert client.get("/").status_code == 200 and info["llm"] == "ollama"
    assert info["company"] == "Muster Metallbau GmbH" and "handbook.de.md" in info["documents"]

    def until(socket, kind):
        got = []
        while True:
            msg = socket.receive()
            if msg.get("bytes") is not None:
                got.append("wav")
                continue
            ev = json.loads(msg["text"])
            got.append(ev["type"])
            if ev["type"] == kind:
                return got, ev

    with client.websocket_connect("/ws") as socket:
        until(socket, "tickets")
        socket.send_bytes((np.zeros(16_000, dtype=np.int16)).tobytes())
        got, _ = until(socket, "done")
        assert "confirm_request" in got and "wav" in got
        socket.send_json({"type": "confirm", "yes": True})
        got, _ = until(socket, "done")
        assert "action" in got
        _, ev = until(socket, "tickets")
        assert ev["tickets"][-1]["machine_id"] == 4

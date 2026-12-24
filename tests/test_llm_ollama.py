"""Ollama backend tool loop against a scripted fake client (no server needed)."""
from __future__ import annotations

from types import SimpleNamespace as NS

import httpx

from functions.tools import ShopFloor
from pipeline.llm import APOLOGY, NOT_UNDERSTOOD, make_assistant
from pipeline.llm_ollama import OllamaAssistant


def chunks(text="", tool_calls=None):
    """One scripted streamed response: text in 4-char pieces, tool calls, then done."""
    out = [NS(message=NS(content=text[i : i + 4], tool_calls=None), done=False) for i in range(0, len(text), 4)]
    calls = [NS(function=NS(name=n, arguments=a)) for n, a in (tool_calls or [])]
    out.append(NS(message=NS(content="", tool_calls=calls or None), done=True,
                  done_reason="stop", prompt_eval_count=50, eval_count=10))
    return out


class FakeOllama:
    def __init__(self, script):
        self.script, self.requests = list(script), []

    def chat(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return iter(item)


def make(script, **kw):
    client = FakeOllama(script)
    return OllamaAssistant(ShopFloor(), client=client, **kw), client


def test_tool_loop():
    a, client = make([
        chunks(tool_calls=[("get_line_status", {"line_id": 3})]),
        chunks("Linie 3 steht."),
    ])
    r = a.respond("Status Linie 3?", "de")
    assert r.text == "Linie 3 steht." and r.requests == 2
    assert [(c.name, c.ok) for c in r.tool_calls] == [("get_line_status", True)]
    tool_msg, reminder = client.requests[1]["messages"][-2:]
    assert tool_msg["role"] == "tool" and '"stopped"' in tool_msg["content"]
    # language repeated after tool results (German data made the 3B model drift)
    assert reminder == {"role": "user", "content": "Reply in German."}
    assert client.requests[0]["think"] is False
    assert client.requests[0]["messages"][0]["role"] == "system"
    # Before the first request the note also repeats the general-answer marker rule.
    assert client.requests[0]["messages"][-1] == {
        "role": "user", "content": 'Reply in German. If you answer without a tool, start with "Allgemein gesagt,".'}
    # The only system message is the first one: Ollama moves every system message
    # into the top block, so another one would invalidate the cached prompt prefix.
    for req in client.requests:
        assert [m["role"] for m in req["messages"]].count("system") == 1


def test_leading_whitespace_stripped_and_space_between_rounds():
    a, _ = make([
        chunks("\n\nMoment.", [("list_alarms", {"line_id": 3})]),
        chunks("Drei Alarme."),
    ])
    assert a.respond("Alarme Linie 3?", "de").text == "Moment. Drei Alarme."


def test_connection_error_gives_apology():
    a, _ = make([httpx.ConnectError("refused")])
    assert "".join(a.stream("hi", "en")) == APOLOGY["en"]
    assert a.last.error and a.history == []


def test_empty_model_reply_gets_a_spoken_fallback():
    # Seen after an Ollama update: the model stops at once, no text and no tool call.
    a, client = make([chunks(""), chunks("Linie 2 läuft.")])
    out = "".join(a.stream("Leg bitte ein Ticket von Maschine 2 an. Die Brüße macht komische Geräusche.", "de"))
    r = a.last
    assert out == r.text == NOT_UNDERSTOOD["de"] and r.empty_fallback and r.first_token_ms is not None
    assert r.route == "general" and not r.tool_calls
    # The history keeps user/assistant pairs, so the next turn works normally.
    assert a.history[-1] == {"role": "assistant", "content": NOT_UNDERSTOOD["de"]}
    assert a.respond("Wie läuft Linie 2?", "de").text == "Linie 2 läuft." and not a.last.empty_fallback


def test_no_fallback_for_a_deferred_ticket():
    a, _ = make([chunks(tool_calls=[("create_ticket", {"machine_id": 7, "description": "Leck", "priority": "high"})])],
                confirm=lambda name, args: None)  # None = defer, the app asks the user
    r = a.respond("Ticket für Maschine 7, Leck, Priorität hoch.", "de")
    assert r.pending and r.text == "" and not r.empty_fallback


def test_factory():
    assert isinstance(make_assistant("ollama", client=FakeOllama([])), OllamaAssistant)
    assert make_assistant("ollama", client=FakeOllama([])).model == "qwen2.5:3b"


def test_manual_question_is_prefetched_before_the_llm():
    a, client = make([chunks("Laut Handbuch zuerst absperren.")])
    r = a.respond("Was muss ich tun, bevor ich eine Maschine öffne?", "de")
    assert r.prefetched and r.requests == 1
    assert [c.name for c in r.tool_calls] == ["ask_knowledge"]
    msgs = client.requests[0]["messages"]
    assert msgs[-3]["tool_calls"][0]["function"]["name"] == "ask_knowledge"
    assert msgs[-2]["role"] == "tool" and "handbook.de.md#LOTO" in msgs[-2]["content"]
    # A document answer must not be marked as general knowledge: no marker rule anywhere.
    assert not any("Allgemein gesagt" in str(m.get("content")) for m in msgs[1:])


def test_safety_question_covered_by_the_documents_is_prefetched():
    # No how-to phrasing, so only the safety check catches it; the model must not be
    # left to answer it from general knowledge.
    a, client = make([chunks("Laut Handbuch: absperren und abschließen.")])
    r = a.respond("Lockout-Regeln für die Presse?", "de")
    assert r.prefetched and r.requests == 1 and not r.guarded
    assert [c.name for c in r.tool_calls] == ["ask_knowledge"]
    assert not any("Allgemein gesagt" in str(m.get("content")) for m in client.requests[0]["messages"][1:])


def test_no_prefetch_for_status_questions_or_when_disabled():
    a, _ = make([chunks(tool_calls=[("get_line_status", {"line_id": 2})]), chunks("Linie 2 läuft.")])
    assert not a.respond("Wie ist der Status von Linie 2?", "de").prefetched
    a, client = make([chunks("Ok.")], route_knowledge=False)
    assert not a.respond("How do I reset the emergency stop?", "en").prefetched
    assert client.requests[0]["messages"][-1]["content"].startswith("Reply in English. If you answer without a tool")


def test_no_prefetch_when_the_handbook_has_nothing():
    a, client = make([chunks(tool_calls=[("ask_knowledge", {"question": "E-999"})]), chunks("Nicht im Handbuch.")])
    r = a.respond("Was bedeutet E-999?", "de")
    assert not r.prefetched and r.requests == 2

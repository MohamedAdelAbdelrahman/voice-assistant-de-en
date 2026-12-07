"""Confirmation before create_ticket: yes/no parsing, fixed sentences, deferral in both backends."""
from __future__ import annotations

import pytest

from pipeline.confirm import action_cancelled, action_done, confirmation_question, parse_yes_no
from tests.test_llm import make as make_claude, text_block, tool_block
from tests.test_llm_ollama import chunks, make as make_ollama

TICKET = {"machine_id": 4, "description": "Spindel überhitzt", "priority": "high"}


@pytest.mark.parametrize("text", ["Ja.", "Ja, bitte.", "Jawohl", "Genau, mach das.", "Leg es an.", "Okay.",
                                  "Yes.", "Yeah, go ahead.", "Sure.", "Yes please", "Confirm."])
def test_yes(text):
    assert parse_yes_no(text) is True


@pytest.mark.parametrize("text", ["Nein.", "Nee, lass mal.", "Abbrechen!", "Nein, bitte nicht.", "No.",
                                  "Cancel.", "No, don't.", "Wait.", "Ja, nein, doch nicht.", "Yes, no, cancel."])
def test_no_wins(text):
    assert parse_yes_no(text) is False


@pytest.mark.parametrize("text", ["", "Wie ist der Status von Linie 2?", "Ja, und wie läuft eigentlich Linie 2 heute?",
                                  "Show me the alarms.", "Maschine 4", "machine four"])
def test_anything_else_is_not_an_answer(text):
    assert parse_yes_no(text) is None


def test_question_reads_the_ticket_back():
    assert confirmation_question("create_ticket", TICKET, "de") == \
        "Soll ich das Ticket anlegen? Maschine 4, Priorität hoch: Spindel überhitzt."
    assert confirmation_question("create_ticket", {"machine_id": 7, "description": "leak."}, "en") == \
        "Shall I create the ticket? Machine 7, medium priority: leak."


def test_done_and_cancelled_sentences():
    out = {"created": True, "ticket": {"id": "T-0043", "machine_id": 4}}
    assert action_done("create_ticket", out, "de") == "Ticket 43 für Maschine 4 ist angelegt."
    assert action_done("create_ticket", out, "en") == "Ticket 43 for machine 4 is created."
    assert "nicht geklappt" in action_done("create_ticket", {"error": "machine 99 does not exist"}, "de")
    assert action_cancelled("en") == "Okay, no ticket was created."


def test_ollama_defers_ticket_and_ends_turn():
    a, client = make_ollama([chunks(tool_calls=[("create_ticket", TICKET)])], confirm=lambda n, args: None)
    before = len(a.shop.data["tickets"])
    r = a.respond("Leg ein Ticket für Maschine 4 an, Spindel überhitzt.", "de")
    assert len(a.shop.data["tickets"]) == before  # nothing created
    assert r.pending and r.pending.name == "create_ticket" and r.pending.args == TICKET
    assert r.requests == 1 and r.text == ""  # no second LLM round: the app asks the user
    assert a.history[-1]["role"] == "tool" and "awaiting_confirmation" in a.history[-1]["content"]


def test_claude_defers_ticket_and_ends_turn():
    a, client = make_claude([([tool_block("t1", "create_ticket", TICKET)], "tool_use")], confirm=lambda n, args: None)
    r = a.respond("ticket for machine 4", "en")
    assert r.pending and r.requests == 1 and len(client.requests) == 1
    assert a.history[-1]["content"][0]["tool_use_id"] == "t1"  # every tool_use has its result


def test_read_only_tools_never_ask():
    asked = []
    a, _ = make_ollama([chunks(tool_calls=[("get_line_status", {"line_id": 2})]), chunks("Linie 2 läuft.")],
                       confirm=lambda n, args: asked.append(n))
    r = a.respond("Status Linie 2?", "de")
    assert asked == [] and r.pending is None and r.text == "Linie 2 läuft."


def test_claude_declined_still_answers():
    a, _ = make_claude([([tool_block("t1", "create_ticket", TICKET)], "tool_use"),
                        ([text_block("Okay.")], "end_turn")], confirm=lambda n, args: False)
    r = a.respond("ticket", "en")
    assert r.pending is None and r.text == "Okay."

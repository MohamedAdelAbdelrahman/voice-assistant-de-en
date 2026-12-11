"""Interpreter mode against the scripted fake Ollama client."""
from __future__ import annotations

import httpx

from pipeline.interpreter import Interpreter, glossary_hits, mode_command
from pipeline.llm import APOLOGY
from pipeline.llm_ollama import OllamaAssistant
from tests.test_llm_ollama import FakeOllama, chunks


def test_translates_into_the_other_language():
    client = FakeOllama([chunks("\nLine 2 is running.")])
    it = Interpreter(client=client)
    assert "".join(it.stream("Linie 2 läuft.", "de")) == "Line 2 is running."
    req = client.requests[0]
    assert "tools" not in req and req["think"] is False
    assert req["messages"][-1]["content"] == "Translate into English:\nLinie 2 läuft."
    assert it.target("en") == "de" and it.last.first_token_ms is not None


def test_same_num_ctx_as_the_assistant():
    # Ollama reloads the model when num_ctx changes (11.7 s on the first translation).
    assert Interpreter(client=object()).options["num_ctx"] == OllamaAssistant(client=object()).options["num_ctx"]


def test_connection_error_apologizes_in_the_target_language():
    it = Interpreter(client=FakeOllama([httpx.ConnectError("down")]))
    assert "".join(it.stream("Hello", "en")) == APOLOGY["de"] and it.last.error


GLOSSARY = {"Spindel": "spindle", "Lager": "bearing", "Kühlmittel": "coolant",
            "Kühlmittelfilter": "coolant filter", "Not-Aus": "emergency stop"}


def test_glossary_terms_go_into_the_request_not_the_system_prompt():
    client = FakeOllama([chunks("The spindle bearing is worn."), chunks("Guten Morgen.")])
    it = Interpreter(client=client, glossary=GLOSSARY)
    "".join(it.stream("Das Spindellager ist verschlissen.", "de"))
    "".join(it.stream("Good morning.", "en"))
    first, second = client.requests
    assert first["messages"][0] == second["messages"][0]  # same system prompt: Ollama keeps its cache
    assert first["messages"][-1]["content"] == ("Translate into English. Glossary: Spindel = spindle:\n"
                                                "Das Spindellager ist verschlissen.")
    assert second["messages"][-1]["content"] == "Translate into German:\nGood morning."
    assert it.last_terms == []


def test_glossary_hits_german_compounds_and_short_words():
    assert glossary_hits("Die Spindel ist heiß, das Lager auch.", "de", GLOSSARY) == [
        ("Spindel", "spindle"), ("Lager", "bearing")]
    # longest match wins; "Lager" does not match inside "Lagerhalle"
    assert glossary_hits("Der Kühlmittelfilter liegt in der Lagerhalle.", "de", GLOSSARY) == [
        ("Kühlmittelfilter", "coolant filter")]
    assert glossary_hits("Not Aus gedrückt", "de", GLOSSARY) == [("Not-Aus", "emergency stop")]


def test_glossary_hits_english_uses_the_reverse_direction():
    assert glossary_hits("Replace both bearings and the coolant filter.", "en", GLOSSARY) == [
        ("bearing", "Lager"), ("coolant filter", "Kühlmittelfilter")]
    assert glossary_hits("anything", "en", {}) == []


def test_mode_commands():
    for text in ("Dolmetscher-Modus", "Dolmetschermodus bitte", "Interpreter mode.", "Can you translate for me?"):
        assert mode_command(text) == "interpreter", text
    for text in ("Assistent-Modus.", "Dolmetscher aus", "Interpreter mode off", "Zurück zum Assistentenmodus"):
        assert mode_command(text) == "assistant", text
    for text in ("Wie läuft Linie 3?", "", "Ich brauche eine Übersetzung von dem Handbuch für die Spätschicht heute"):
        assert mode_command(text) is None, text


def test_other_scripts_are_dropped_before_tts():
    it = Interpreter(client=FakeOllama([chunks("Der Versiegler ist gestoppt停止。")]))
    assert "".join(it.stream("The sealer stopped.", "en")) == "Der Versiegler ist gestoppt"
    assert it.last_dropped == "停止。"

"""Interpreter mode against the scripted fake Ollama client."""
from __future__ import annotations

import httpx

from pipeline.interpreter import Interpreter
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

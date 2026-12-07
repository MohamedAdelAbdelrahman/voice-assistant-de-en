"""Interpreter mode: German speech -> English speech and the other way round.

Day 9 version: the mode switch in the live UI routes the transcript here instead
of to the assistant. The LLM translates (no tools), and the answer is spoken in
the *other* language. Day 11 adds the company glossary, switching by voice and
the translation-quality eval.

Note: this uses a different system prompt than the assistant, so the Ollama KV
cache for the assistant's prompt prefix is lost when switching modes; the first
assistant turn after a switch re-reads it (~0.5 s).
"""
from __future__ import annotations

import time
from typing import Any, Iterator

import httpx
import ollama

from pipeline.llm import APOLOGY, LANG_NAMES, TurnResult
from pipeline.llm_ollama import DEFAULT_OLLAMA_MODEL

OTHER = {"de": "en", "en": "de"}

INTERPRETER_PROMPT = """\
You are an interpreter on a factory shop floor between German and English speakers. \
Translate what the user says into the target language named in the message. \
Output only the translation, as plain spoken text: no quotes, notes or explanations, \
and never answer the content. Keep alarm codes (E-204), machine and line numbers, \
names and units unchanged."""


class Interpreter:
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        client: Any | None = None,
        host: str | None = None,
        keep_alive: str = "30m",
        num_ctx: int = 3072,
    ) -> None:
        self.model = model
        self.client = client or ollama.Client(host=host, timeout=120)
        self.keep_alive = keep_alive
        # Same num_ctx as the assistant: Ollama reloads the model when it changes
        # (measured: 11.7 s to the first token on the first translation with 1024).
        self.options = {"num_ctx": num_ctx, "num_predict": 200, "temperature": 0.1}
        self.last = TurnResult(model=model)

    @staticmethod
    def target(language: str) -> str:
        return OTHER.get(language, "de")

    def stream(self, text: str, language: str) -> Iterator[str]:
        """Yield the translation of ``text`` (spoken in ``language``) into the other language."""
        target = self.target(language)
        result = self.last = TurnResult(model=self.model)
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": INTERPRETER_PROMPT},
            {"role": "user", "content": f"Translate into {LANG_NAMES[target]}:\n{text}"},
        ]
        result.requests = 1
        try:
            started = False
            for chunk in self.client.chat(model=self.model, messages=messages, stream=True, think=False,
                                          options=self.options, keep_alive=self.keep_alive):
                delta = chunk.message.content or ""
                if not started:
                    delta = delta.lstrip()
                    if not delta:
                        continue
                    started = True
                    result.first_token_ms = round((time.perf_counter() - t0) * 1000, 1)
                result.text += delta
                yield delta
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as e:
            result.error = f"{type(e).__name__}: {e}"
            result.text = APOLOGY[target]
            yield APOLOGY[target]
        result.total_ms = round((time.perf_counter() - t0) * 1000, 1)

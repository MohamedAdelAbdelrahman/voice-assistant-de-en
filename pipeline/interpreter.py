"""Interpreter mode: German speech -> English speech and the other way round.

For example a worker talking to a foreign service technician. The transcript goes
to the LLM (no tools), and the translation is spoken in the *other* language.

* **Company glossary** (``glossary:`` in ``company.yaml``, German -> English): the
  terms found in a sentence are added to that sentence's request ("Spindel =
  spindle"), so technical words come out the same every time. Only the matching
  terms are sent, and they go into the user message, not the system prompt: the
  system prompt stays the same for every sentence, so Ollama keeps its cached
  prefix.
* **Switching by voice**: ``mode_command`` recognizes short commands such as
  "Dolmetscher-Modus", "interpreter mode", "Assistent-Modus" or "Dolmetscher aus".
  They are matched in code, without the LLM, in both modes.

Note: the assistant uses a different system prompt, so the Ollama KV cache for the
assistant's prompt prefix is lost when switching modes; the first assistant turn
after a switch re-reads it (~0.5 s).
"""
from __future__ import annotations

import re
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
names and units unchanged. When the message lists glossary terms, use exactly those translations. \
Write only German or English in Latin letters, never Chinese or any other script."""

# qwen2.5 sometimes slips into Chinese mid-sentence (3 of 292 eval translations before
# the prompt rule). Such characters are dropped before Piper sees them.
_FOREIGN_SCRIPT = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uff00-\uffef]+")

# --- glossary --------------------------------------------------------------


def _term_pattern(term: str, lang: str) -> re.Pattern[str]:
    t = re.escape(term.lower()).replace(r"\-", "[- ]?").replace(r"\ ", "[- ]?")
    if lang == "de":
        # German compounds and inflection: "Spindel" also matches "Spindellager", "Spindeln".
        # Short words must stand alone ("Lager" should not match "Lagerhalle").
        return re.compile(rf"(?<!\w){t}" + (r"\w*" if len(term) >= 6 else r"(?:n|s|e|en|es)?\b"))
    return re.compile(rf"\b{t}(?:s|es)?\b")  # English: plural


def glossary_hits(text: str, language: str, glossary: dict[str, str]) -> list[tuple[str, str]]:
    """Glossary pairs (source term, target term) whose source term occurs in ``text``.

    ``glossary`` maps German to English; for English input it is used the other way
    round. A term inside a longer matching term ("Kühlmittel" in "Kühlmittelfilter")
    is left out.
    """
    if not glossary:
        return []
    pairs = list(glossary.items()) if language == "de" else [(en, de) for de, en in glossary.items()]
    low = text.lower()
    spans: list[tuple[int, int, str, str]] = []
    seen: set[str] = set()
    for src, tgt in sorted(pairs, key=lambda p: -len(p[0])):  # longest first
        if src.lower() in seen:
            continue
        for m in _term_pattern(src, language).finditer(low):
            if not any(s <= m.start() and m.end() <= e for s, e, _, _ in spans):
                spans.append((m.start(), m.end(), src, tgt))
                seen.add(src.lower())
                break
    return [(s, t) for _, _, s, t in sorted(spans)]


def translation_request(text: str, target: str, hits: list[tuple[str, str]]) -> str:
    head = f"Translate into {LANG_NAMES[target]}"
    if hits:
        head += ". Glossary: " + "; ".join(f"{s} = {t}" for s, t in hits)
    return f"{head}:\n{text}"


# --- switching by voice ----------------------------------------------------

_INTERP = r"(dolmetsch\w*|übersetz\w*|uebersetz\w*|interpret\w*|translat\w*)"
_OFF = r"\b(aus|ausschalten|beenden|stopp?|off|end|exit|verlassen|zurück)\b"
_ASSISTANT = r"\b(assistent\w*|assistant)[- ]?(modus|mode)\b|\bassistentenmodus\b|\bback to (the )?assistant\b"
MAX_COMMAND_WORDS = 6

MODE_REPLY = {
    "interpreter": {"de": "Dolmetscher-Modus. Sprechen Sie Deutsch oder Englisch, ich übersetze.",
                    "en": "Interpreter mode. Speak German or English and I will translate."},
    "assistant": {"de": "Assistent-Modus. Wie kann ich helfen?",
                  "en": "Assistant mode. How can I help?"},
}


def mode_command(text: str) -> str | None:
    """``"interpreter"``, ``"assistant"`` or ``None`` for a short spoken mode command.

    Only short utterances count (at most six words), so a sentence that happens to
    contain "translation" or "Dolmetscher" is still translated or answered normally.
    """
    low = text.lower().strip()
    words = re.findall(r"\w+", low)
    if not words or len(words) > MAX_COMMAND_WORDS:
        return None
    if re.search(_ASSISTANT, low):
        return "assistant"
    if re.search(_INTERP, low):
        return "assistant" if re.search(_OFF, low) else "interpreter"
    return None


# --- the interpreter -------------------------------------------------------


class Interpreter:
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        client: Any | None = None,
        host: str | None = None,
        keep_alive: str = "30m",
        num_ctx: int = 3072,
        glossary: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.client = client or ollama.Client(host=host, timeout=120)
        self.keep_alive = keep_alive
        self.glossary = dict(glossary or {})
        # Same num_ctx as the assistant: Ollama reloads the model when it changes
        # (measured: 11.7 s to the first token on the first translation with 1024).
        self.options = {"num_ctx": num_ctx, "num_predict": 200, "temperature": 0.1}
        self.last = TurnResult(model=model)
        self.last_terms: list[tuple[str, str]] = []
        self.last_dropped = ""  # characters in another script removed from the last translation

    @staticmethod
    def target(language: str) -> str:
        return OTHER.get(language, "de")

    def warmup(self) -> None:
        for _ in self.stream("Guten Morgen.", "de"):
            pass

    def stream(self, text: str, language: str) -> Iterator[str]:
        """Yield the translation of ``text`` (spoken in ``language``) into the other language."""
        target = self.target(language)
        result = self.last = TurnResult(model=self.model)
        self.last_terms = glossary_hits(text, language, self.glossary)
        self.last_dropped = ""
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": INTERPRETER_PROMPT},
            {"role": "user", "content": translation_request(text, target, self.last_terms)},
        ]
        result.requests = 1
        try:
            started = False
            for chunk in self.client.chat(model=self.model, messages=messages, stream=True, think=False,
                                          options=self.options, keep_alive=self.keep_alive):
                delta = chunk.message.content or ""
                if _FOREIGN_SCRIPT.search(delta):
                    self.last_dropped += "".join(_FOREIGN_SCRIPT.findall(delta))
                    delta = _FOREIGN_SCRIPT.sub("", delta)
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

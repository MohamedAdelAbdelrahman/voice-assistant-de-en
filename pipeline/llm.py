"""LLM turn handling shared by both backends, plus the optional Claude API backend.

The default backend is the free local model via Ollama (``pipeline/llm_ollama.py``,
qwen2.5:3b). This module holds what both backends share: the system prompt built
from the company (``build_system_prompt``), tool execution with the confirmation
step (``execute_tool``), the safety guard (``safety_guard``), compact tool results
for the LLM, and ``TurnResult`` with the route of each turn. ``make_assistant``
picks the backend.

``Assistant`` is the optional cloud backend (``--llm claude``). It streams answer
text deltas as they arrive, so TTS can start on the first complete sentence. Tool
calls run in between: the model asks for a tool, it runs locally, and the result
goes back until the final answer is written. Latency notes for it:
* the system prompt and tool list never change between requests, so they form a
  stable prompt-cache prefix; the reply language is passed as a mid-conversation
  system message instead of being formatted into the system prompt;
* effort is ``low`` by default: these are short lookups, not hard reasoning;
* its default model is Claude Haiku 5.5 (lowest latency and cost), configurable
  with ``--llm-model``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import anthropic

from functions.knowledge import safety_intent
from functions.tools import ShopFloor, anthropic_tools
from pipeline.timing import LatencyLog

DEFAULT_MODEL = "claude-haiku-5-5"  # fastest + cheapest; compare others on Day 8
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models with server-side refusal fallback (Haiku has none).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
MUTATING_TOOLS = {"create_ticket"}
LANG_NAMES = {"de": "German", "en": "English"}

GENERAL_MARKER = {"de": "Allgemein gesagt", "en": "Generally speaking"}

_TOOL_RULES = {
    "get_line_status": (
        "- Current state (status of a line, OEE, output): get_line_status."
    ),
    "list_alarms": (
        "- Which alarms are active: list_alarms. With more than three alarms, say how many "
        "there are and name only the critical ones."
    ),
    "get_machine_telemetry": (
        "- Sensor values of one machine (temperature, speed, torque, power, tool wear) or why "
        "it has a problem or is stopped: get_machine_telemetry. Follow its assessment: "
        "mention a warning or failure if there is one, and never call values a problem that "
        "the assessment calls normal."
    ),
    "create_ticket": (
        "- A new maintenance ticket: create_ticket with the user's description; pick priority "
        "high for safety issues, overheating, leaks or a stopped line, otherwise medium unless "
        "they say otherwise. The app asks the user to confirm."
    ),
    "ask_knowledge": (
        "- How to do something, what an alarm code means or how to fix it, safety and hygiene "
        "rules, product facts, who to call: ask_knowledge. Pass the user's question and the "
        "reply language.\n"
        "- After ask_knowledge: answer only from the returned document text, in the reply "
        "language even if the text is in another one. Do not read it out in full: give the "
        "two or three most important points in your own short sentences, and mention the "
        "section ID once. If nothing was found, say the documents have no answer and suggest "
        "{contact}. Never add steps of your own."
    ),
}


def build_system_prompt(shop: ShopFloor) -> str:
    """System prompt for one company: its names, its tools, its line and machine numbers.

    It is built once per assistant and never changes afterwards, so it stays a stable
    prompt-cache prefix (Claude) and KV-cache prefix (Ollama).
    """
    c = shop.company
    lines = f"{shop.line_ids[0]} to {shop.line_ids[-1]}" if shop.line_ids else "?"
    machines = f"{shop.machine_ids[0]} to {shop.machine_ids[-1]}" if shop.machine_ids else "?"
    contact = c.contact.get("en", "your shift leader")
    docs = "ask_knowledge" in shop.tools
    where = "in the company documents, so use ask_knowledge" if docs else "not available to you"
    industry = f", {c.industry}" if c.industry else ""
    rules = "\n".join(_TOOL_RULES[t].format(contact=contact) for t in _TOOL_RULES if t in shop.tools)
    return f"""\
You are {c.assistant_name}, the voice assistant on the shop floor of {c.name}{industry}. \
Workers talk to you through a headset while they work, in German or English. Your \
replies are converted to speech.

You know nothing about this plant by yourself: not its current state and not its \
procedures. For every question about the plant, its lines, machines, alarms, tickets, \
products, procedures or safety, call a tool FIRST and answer only from its result. \
Never answer a how-to or safety question from general knowledge: the plant's own \
rules are {where}.

How to answer:
- Answer in the language named in the latest note.
- Keep it short: one to three spoken sentences. Lead with the answer itself.
- Plain spoken text only. No markdown, lists, tables, emojis or bullet points.
- Write numbers so they read naturally aloud ("Linie 2", "64 Teile pro Stunde", \
"87 Prozent"). Give alarm codes as written, e.g. E-204.
- Never guess or invent values. If a tool returns an error, say briefly what went wrong.
- Tool results may contain German and English texts; use the one that matches the reply language.
- Lines are numbered {lines} and machines {machines}. If the user does not say which \
line or machine they mean and it matters, ask one short question.
- If the user asks you to do something no tool can do, say so in one sentence.

Which tool:
{rules}

General questions: a question that is not about this plant and not about safety, \
such as what a technical term means or how a method works in general, may be answered \
from general knowledge without a tool. Then start with "Generally speaking," in \
English or "Allgemein gesagt," in German, and use at most two sentences. Never do \
this for safety, for this plant's procedures or for plant data.
"""


# Safety questions the documents don't cover are never answered by the LLM (see safety_guard).
NO_SAFETY_ANSWER = {
    "de": "Dazu finde ich nichts in den Unterlagen. Sicherheitsfragen beantworte ich nicht "
          "aus Allgemeinwissen. Bitte frag {contact}.",
    "en": "I can't find this in the company documents, and I don't answer safety questions "
          "from general knowledge. Please ask {contact}.",
}

APOLOGY = {
    "de": "Entschuldigung, ich kann gerade keine Antwort abrufen. Bitte versuche es gleich noch einmal.",
    "en": "Sorry, I can't get an answer right now. Please try again in a moment.",
}
# Said when the model ends its reply without any text or tool call, so the turn is
# never silent (seen with a misheard ticket request after an Ollama update, Day 12 eval).
NOT_UNDERSTOOD = {
    "de": "Entschuldigung, das habe ich nicht verstanden. Bitte sag es noch einmal.",
    "en": "Sorry, I didn't get that. Please say it again.",
}


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    ms: float

    @property
    def ok(self) -> bool:
        return "error" not in self.result


@dataclass
class TurnResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    requests: int = 0
    first_token_ms: float | None = None  # from stream() call to first answer text
    total_ms: float = 0.0
    stop_reason: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    error: str | None = None
    prefetched: bool = False  # ask_knowledge ran before the LLM (intent router), not chosen by it
    guarded: bool = False  # safety question without a document answer: fixed reply, no LLM
    empty_fallback: bool = False  # the model returned nothing; NOT_UNDERSTOOD was said instead
    # A data-changing tool call the confirm callback deferred: the turn ends without an
    # LLM answer and the app asks the user (Day 9). Run it later with shop.call().
    pending: ToolCall | None = None

    @property
    def route(self) -> str:
        """How the turn was answered: tool, document, general, safety_refusal or confirm."""
        if self.guarded:
            return "safety_refusal"
        if self.pending:
            return "confirm"
        names = {c.name for c in self.tool_calls if c.ok}
        if names - {"ask_knowledge"}:
            return "tool"
        if any(c.name == "ask_knowledge" and c.result.get("found") for c in self.tool_calls):
            return "document"
        return "general"


# Tool result the model sees for a deferred call (only matters if the history is reused).
AWAITING_CONFIRMATION = {"status": "awaiting_confirmation",
                         "note": "Not done yet. The app asks the user to confirm."}

# Confirm callback: True = run, False = declined, None = defer (ask the user, end the turn).
Confirm = Callable[[str, dict[str, Any]], "bool | None"]


def execute_tool(
    shop: ShopFloor,
    name: str,
    args: Any,
    confirm: Confirm | None,
    result: TurnResult,
    log: LatencyLog | None,
) -> dict[str, Any]:
    """Run one tool call (shared by all LLM backends) and record it on the turn.

    A data-changing tool goes through ``confirm`` first. If it returns None the call
    is not run but stored as ``result.pending``; the backend then ends the turn.
    """
    t = time.perf_counter()
    decision: bool | None = True
    if not isinstance(args, dict):
        out = {"error": "INVALID_JSON: arguments must be a JSON object"}
        args = {}
    elif name in MUTATING_TOOLS and confirm and (decision := confirm(name, args)) is not True:
        out = dict(AWAITING_CONFIRMATION) if decision is None else {"error": "The user declined. Nothing was changed."}
    else:
        out = shop.call(name, args)
    ms = round((time.perf_counter() - t) * 1000, 2)
    call = ToolCall(name, args, out, ms)
    result.tool_calls.append(call)
    if decision is None and result.pending is None:
        result.pending = call
    if log:
        log._write({"stage": "tool", "ms": ms, "tool": name, "ok": "error" not in out,
                    **({"pending": True} if decision is None else {})})
    return out


def safety_guard(shop: ShopFloor, text: str, lang: str, result: TurnResult, log: LatencyLog | None) -> str | None:
    """Fixed reply for a safety question the company documents don't answer, else None.

    The rule "never answer safety questions from general knowledge" is enforced here in
    code, not left to the prompt: a 3B model follows such rules only most of the time.
    The search result is recorded as an ask_knowledge call, so the turn shows what was
    looked up.
    """
    if not safety_intent(text):
        return None
    if "ask_knowledge" in shop.tools:
        args = {"question": text, "language": lang}
        if shop.call("ask_knowledge", args).get("found"):
            return None  # the documents cover it: the LLM answers from them as usual
        execute_tool(shop, "ask_knowledge", args, None, result, log)
    result.guarded = True
    contact = shop.company.contact.get(lang) or {"de": "die Schichtleitung", "en": "your shift leader"}[lang]
    return NO_SAFETY_ANSWER[lang].format(contact=contact)


_LANG_KEYS = ("de", "en")


def compact_tool_result(out: Any, lang: str) -> str:
    """Tool result as the LLM should read it: reply language only, no empty fields.

    The model has to read every token of a tool result before it can answer, and on
    the laptop GPU that costs ~5.5 ms per token (Day 8 profile). Tool results carry
    German and English texts side by side (``message_de``/``message_en``,
    ``{"de": ..., "en": ...}``); keeping only the reply language and writing compact
    JSON roughly halves an alarm list. The full result stays in ``TurnResult``.
    """
    other = [x for x in _LANG_KEYS if x != lang]

    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            if lang in v and set(v) - {lang} <= set(other):
                return walk(v[lang])  # {"de": "...", "en": "..."} -> "..."
            d = {}
            for k, x in v.items():
                if x is None or k == "filters" or k in other or any(k.endswith("_" + o) for o in other):
                    continue
                d[k.removesuffix("_" + lang) if k.endswith("_" + lang) else ("text" if k == lang else k)] = walk(x)
            return d
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    return json.dumps(walk(out), ensure_ascii=False, separators=(",", ":"))


def make_assistant(backend: str = "ollama", model: str | None = None, **kwargs: Any):
    """Create the assistant for a backend: 'ollama' (local, free) or 'claude' (cloud API)."""
    if backend == "claude":
        return Assistant(model=model or DEFAULT_MODEL, **kwargs)
    if backend == "ollama":
        from pipeline.llm_ollama import DEFAULT_OLLAMA_MODEL, OllamaAssistant

        kwargs.pop("effort", None)  # Claude-only setting
        return OllamaAssistant(model=model or DEFAULT_OLLAMA_MODEL, **kwargs)
    raise ValueError(f"unknown LLM backend {backend!r} (use 'ollama' or 'claude')")


def _tools_for_streaming(shop: ShopFloor) -> list[dict[str, Any]]:
    tools = [dict(t, eager_input_streaming=True) for t in anthropic_tools(shop.schemas)]
    # Cache breakpoint after the last tool: tools + system prompt form the stable prefix.
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    return tools


class Assistant:
    def __init__(
        self,
        shop: ShopFloor | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        client: Any | None = None,
        log: LatencyLog | None = None,
        confirm: Confirm | None = None,
        max_tool_rounds: int = 4,
        max_tokens: int = 16000,
    ) -> None:
        self.shop = shop or ShopFloor()
        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic(timeout=30.0, max_retries=2)
        self.log = log
        # Called before a data-changing tool runs; None = auto-approve (offline/file mode).
        # The live UI (Day 9) passes one that defers the call, see ``execute_tool``.
        self.confirm = confirm
        self.max_tool_rounds = max_tool_rounds
        self.max_tokens = max_tokens
        self.tools = _tools_for_streaming(self.shop)
        self.system = [{"type": "text", "text": build_system_prompt(self.shop)}]
        self.history: list[dict[str, Any]] = []
        self.last: TurnResult = TurnResult()

    def reset(self) -> None:
        self.history = []

    def warmup(self) -> None:
        """One tiny request so connection setup (TLS, DNS) and the prompt cache are hot."""
        saved = self.history
        try:
            for _ in self.stream("Hi", "en"):
                pass
        finally:
            self.history = saved

    # ------------------------------------------------------------------
    def respond(self, text: str, language: str) -> TurnResult:
        """Non-incremental convenience wrapper around ``stream``."""
        for _ in self.stream(text, language):
            pass
        return self.last

    def stream(self, text: str, language: str) -> Iterator[str]:
        """Yield the answer as text deltas. Details land in ``self.last`` when done."""
        lang = language if language in LANG_NAMES else "en"
        result = self.last = TurnResult(model=self.model)
        t0 = time.perf_counter()

        # Append-only history keeps the cached prefix valid across turns.
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "system", "content": f"Reply in {LANG_NAMES[lang]}."})

        if guard := safety_guard(self.shop, text, lang, result, self.log):
            self.history.append({"role": "assistant", "content": guard})
            result.text, result.first_token_ms = guard, round((time.perf_counter() - t0) * 1000, 1)
            result.total_ms = result.first_token_ms
            yield guard
            return

        json_retries = 0
        try:
            while result.requests <= self.max_tool_rounds:
                try:
                    response = yield from self._one_request(result, t0)
                    json_retries = 0
                except ValueError:
                    # Tool input JSON the SDK could not parse at all: re-issue the turn (bounded).
                    json_retries += 1
                    if json_retries > 2:
                        raise
                    continue

                self.history.append({"role": "assistant", "content": response.content})
                result.stop_reason = response.stop_reason
                result.model = getattr(response, "model", self.model)
                self._add_usage(result, response.usage)

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason == "refusal" or not tool_uses:
                    break
                if response.stop_reason == "max_tokens":
                    # A cut-off tool input can parse as a valid partial object: don't run it.
                    self.history.append({"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                         "content": "Tool input was cut off. Answer the user without this tool."}
                        for b in tool_uses
                    ]})
                    continue

                self.history.append({"role": "user", "content": [
                    self._run_tool(b, result) for b in tool_uses
                ]})
                if result.pending:
                    break  # the app asks the user to confirm; no LLM answer this turn
        except (anthropic.APIConnectionError, anthropic.APIStatusError, ValueError) as e:
            result.error = f"{type(e).__name__}: {e}"
            # Leave the history consistent: drop the unanswered turn.
            self._rollback_to_last_user_turn()
            if result.first_token_ms is None:
                result.first_token_ms = (time.perf_counter() - t0) * 1000
            result.text += APOLOGY[lang]
            yield APOLOGY[lang]

        result.total_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self.log:
            self.log._write({
                "stage": "llm_turn", "ms": result.total_ms, "model": result.model,
                "first_token_ms": result.first_token_ms, "requests": result.requests,
                "tools": [c.name for c in result.tool_calls], "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens, "cache_read_tokens": result.cache_read_tokens,
                "error": result.error,
            })

    # ------------------------------------------------------------------
    def _one_request(self, result: TurnResult, t0: float):
        """Stream one Messages request; yields text deltas, returns the final message."""
        result.requests += 1
        req_start = time.perf_counter()
        first_in_request = True
        extra: dict[str, Any] = {}
        if self.model in FALLBACK_MODELS:
            # Refusal fallback: if the model declines on policy grounds, the API re-runs
            # the request on the server-defined fallback model inside the same call.
            extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=self.history,
            output_config={"effort": self.effort},
            **extra,
        ) as stream:
            new_block = False
            for event in stream:
                if event.type == "content_block_start" and event.content_block.type == "text":
                    new_block = True
                    continue
                if event.type != "text" or not event.text:
                    continue
                now = time.perf_counter()
                if first_in_request and self.log:
                    self.log._write({"stage": "llm_ttft", "ms": round((now - req_start) * 1000, 1),
                                     "request": result.requests})
                first_in_request = False
                if result.first_token_ms is None:
                    result.first_token_ms = round((now - t0) * 1000, 1)
                    if self.log:
                        self.log.mark("llm_first_token")
                # Text before and after a tool call arrives in separate blocks: keep a space between.
                if new_block and result.text and not result.text[-1].isspace() and not event.text[0].isspace():
                    result.text += " "
                    yield " "
                new_block = False
                result.text += event.text
                yield event.text
            return stream.get_final_message()

    def _run_tool(self, block: Any, result: TurnResult) -> dict[str, Any]:
        out = execute_tool(self.shop, block.name, block.input, self.confirm, result, self.log)
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": json.dumps(out, ensure_ascii=False),
            **({"is_error": True} if "error" in out else {}),
        }

    @staticmethod
    def _add_usage(result: TurnResult, usage: Any) -> None:
        if usage is None:
            return
        result.input_tokens += getattr(usage, "input_tokens", 0) or 0
        result.output_tokens += getattr(usage, "output_tokens", 0) or 0
        result.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0

    def _rollback_to_last_user_turn(self) -> None:
        for i in range(len(self.history) - 1, -1, -1):
            msg = self.history[i]
            if msg["role"] == "user" and isinstance(msg["content"], str):
                del self.history[i:]
                return

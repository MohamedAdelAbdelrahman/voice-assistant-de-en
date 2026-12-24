"""Local LLM backend via Ollama: free, offline, runs on the GPU if one fits the model.

Same interface as ``pipeline.llm.Assistant`` (``stream``, ``respond``, ``last``,
``reset``, ``warmup``, ``shop``), so the rest of the pipeline doesn't care which
backend answers.

Latency notes:
* ``keep_alive`` keeps the model in (V)RAM between turns - reloading costs seconds;
* the system prompt + tools are identical on every request, so Ollama can reuse
  the KV cache for that prefix instead of re-reading ~1.2k tokens each time.
  That only holds if no other system message is ever sent: Ollama joins *all*
  system messages into the system block at the top of the prompt, before the
  tool definitions. Until Day 8 the reply-language note was a system message, so
  every tool round changed the top of the prompt and the answer request re-read
  everything (1.4 s median). The note is now a user-role message at the end;
* thinking is switched off (``think=False``): short lookups don't need it and
  thinking tokens would delay the first spoken word.
"""
from __future__ import annotations

import time
from typing import Any, Iterator

import httpx
import ollama

from functions.knowledge import knowledge_intent, safety_intent
from functions.tools import ShopFloor, openai_tools
from pipeline.llm import (
    APOLOGY, GENERAL_MARKER, LANG_NAMES, NOT_UNDERSTOOD, Confirm, TurnResult, build_system_prompt, compact_tool_result, execute_tool, safety_guard,
)
from pipeline.timing import LatencyLog

# Chosen on 6 DE/EN test questions (GTX 1650, 4 GB):
#   qwen2.5:3b         6/6 correct tool, 100% on GPU, 2-5 s per turn
#   qwen3:4b-instruct  1/6 - answered from imagination instead of calling tools
#   qwen3:4b           writes its reasoning into the answer despite think=False (minutes per turn)
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"


def _language_note(lang: str, first: bool = False) -> dict[str, str]:
    """Reply-language reminder, sent as the last message before the model writes.

    User role, not system: see the module docstring (system messages would break
    the prompt cache). Ollama merges it with a directly preceding user message.

    Before the first request it also repeats the general-answer rule: in the system
    prompt alone qwen2.5:3b never started a general answer with the marker (0/4 on
    Day 10); right before it writes, it does.
    """
    note = f"Reply in {LANG_NAMES[lang]}."
    if first:
        note += f' If you answer without a tool, start with "{GENERAL_MARKER[lang]},".'
    return {"role": "user", "content": note}


class OllamaAssistant:
    def __init__(
        self,
        shop: ShopFloor | None = None,
        model: str = DEFAULT_OLLAMA_MODEL,
        host: str | None = None,
        client: Any | None = None,
        log: LatencyLog | None = None,
        confirm: Confirm | None = None,
        max_tool_rounds: int = 4,
        num_ctx: int = 3072,  # fits weights + KV cache in 4 GB VRAM; one turn needs ~1.7k
        num_predict: int = 200,  # hard cap per request: spoken answers are short
        temperature: float = 0.2,
        keep_alive: str = "30m",
        route_knowledge: bool = True,  # run ask_knowledge up front for clear how-to/safety questions
    ) -> None:
        self.route_knowledge = route_knowledge
        self.shop = shop or ShopFloor()
        self.model = model
        self.client = client or ollama.Client(host=host, timeout=120)
        self.log = log
        self.confirm = confirm
        self.max_tool_rounds = max_tool_rounds
        self.options = {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": temperature}
        self.keep_alive = keep_alive
        self.tools = openai_tools(self.shop.schemas)
        self.system = {"role": "system", "content": build_system_prompt(self.shop)}
        self.history: list[dict[str, Any]] = []
        self.last = TurnResult(model=model)

    def reset(self) -> None:
        self.history = []

    def warmup(self) -> None:
        """Load the model into memory and prime the KV cache for the system prompt + tools."""
        saved = self.history
        try:
            for _ in self.stream("Hi", "en"):
                pass
        finally:
            self.history = saved

    def respond(self, text: str, language: str) -> TurnResult:
        for _ in self.stream(text, language):
            pass
        return self.last

    def stream(self, text: str, language: str) -> Iterator[str]:
        lang = language if language in LANG_NAMES else "en"
        result = self.last = TurnResult(model=self.model)
        t0 = time.perf_counter()
        start_len = len(self.history)
        self.history.append({"role": "user", "content": text})
        note_at = len(self.history)
        self.history.append(_language_note(lang, first=True))
        if guard := safety_guard(self.shop, text, lang, result, self.log):
            self.history.append({"role": "assistant", "content": guard})
            result.text, result.first_token_ms = guard, round((time.perf_counter() - t0) * 1000, 1)
            result.total_ms = result.first_token_ms
            yield guard
            return
        # Safety questions too: safety_guard lets one through only when the documents cover
        # it, and left to itself the model still answered some from general knowledge
        # ("Allgemein gesagt" in front of a wrong allergen changeover order, demo run).
        if self.route_knowledge and "ask_knowledge" in self.shop.tools and (knowledge_intent(text) or safety_intent(text)):
            self._prefetch_knowledge(text, lang, result)
            if result.prefetched:
                # The answer comes from a document: no general-answer marker (it led to
                # "Allgemein gesagt" in front of a lockout procedure).
                self.history[note_at] = _language_note(lang)

        try:
            while result.requests <= self.max_tool_rounds:
                tool_calls = yield from self._one_request(result, t0)
                if not tool_calls:
                    break
                for tc in tool_calls:
                    name, args = tc.function.name, tc.function.arguments
                    out = execute_tool(self.shop, name, args, self.confirm, result, self.log)
                    self.history.append(
                        {"role": "tool", "tool_name": name, "content": compact_tool_result(out, lang)}
                    )
                if result.pending:
                    break  # the app asks the user to confirm; no LLM answer this turn
                # Tool results contain German names and texts; a 3B model drifts into German
                # unless the reply language is repeated right before it writes the answer.
                self.history.append(_language_note(lang))
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as e:
            result.error = f"{type(e).__name__}: {e}"
            del self.history[start_len:]  # keep history consistent
            if result.first_token_ms is None:
                result.first_token_ms = round((time.perf_counter() - t0) * 1000, 1)
            result.text += APOLOGY[lang]
            yield APOLOGY[lang]

        if not result.text.strip() and not result.pending and not result.error:
            reply = NOT_UNDERSTOOD[lang]
            last = self.history[-1] if self.history else {}
            if last.get("role") == "assistant" and not last.get("content") and not last.get("tool_calls"):
                last["content"] = reply  # keep the history as user/assistant pairs
            else:
                self.history.append({"role": "assistant", "content": reply})
            result.text, result.empty_fallback = reply, True
            if result.first_token_ms is None:
                result.first_token_ms = round((time.perf_counter() - t0) * 1000, 1)
            yield reply

        result.total_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self.log:
            self.log._write({
                "stage": "llm_turn", "ms": result.total_ms, "model": result.model, "backend": "ollama",
                "first_token_ms": result.first_token_ms, "requests": result.requests,
                "tools": [c.name for c in result.tool_calls], "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens, "error": result.error,
            })

    def _prefetch_knowledge(self, text: str, lang: str, result: TurnResult) -> None:
        """Run ask_knowledge before the first LLM request and add it to the history as if
        the model had called it. Saves one LLM round trip, and the model can no longer
        skip the documents. Only used when the search finds something; otherwise the
        model decides on its own (it may still call any tool)."""
        args = {"question": text, "language": lang}
        out = self.shop.call("ask_knowledge", args)
        if not out.get("found"):
            return
        execute_tool(self.shop, "ask_knowledge", args, None, result, self.log)
        result.prefetched = True
        self.history += [
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ask_knowledge", "arguments": args}}]},
            {"role": "tool", "tool_name": "ask_knowledge", "content": compact_tool_result(out, lang)},
            _language_note(lang),
        ]

    def _one_request(self, result: TurnResult, t0: float):
        """Stream one chat request; yields text, returns the tool calls it asked for."""
        result.requests += 1
        req_start = time.perf_counter()
        content, tool_calls = "", []
        new_request = True
        for chunk in self.client.chat(
            model=self.model,
            messages=[self.system, *self.history],
            tools=self.tools,
            stream=True,
            think=False,
            options=self.options,
            keep_alive=self.keep_alive,
        ):
            msg = chunk.message
            if msg.tool_calls:
                tool_calls.extend(msg.tool_calls)
            if msg.content:
                delta = msg.content
                if not content:
                    delta = delta.lstrip()  # small models often start with a newline
                    if not delta:
                        continue
                now = time.perf_counter()
                if new_request and self.log:
                    self.log._write({"stage": "llm_ttft", "ms": round((now - req_start) * 1000, 1),
                                     "request": result.requests})
                if result.first_token_ms is None:
                    result.first_token_ms = round((now - t0) * 1000, 1)
                    if self.log:
                        self.log.mark("llm_first_token")
                # Text before and after a tool round: keep a space between.
                if new_request and result.text and not result.text[-1].isspace():
                    result.text += " "
                    yield " "
                new_request = False
                content += delta
                result.text += delta
                yield delta
            if chunk.done:
                result.stop_reason = chunk.done_reason
                result.input_tokens += chunk.prompt_eval_count or 0
                result.output_tokens += chunk.eval_count or 0

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ]
        self.history.append(assistant_msg)
        return tool_calls

"""Shop-floor tools the LLM can call, with JSON schemas.

The tools read and write plant data through a data adapter
(``functions/adapters.py``); in the demo that is a mock MES snapshot in JSON,
loaded into memory, so every process starts from the same state (reproducible
evals). ``ask_knowledge`` searches the company's own documents
(``functions/knowledge.py``). Which tools exist, and the valid line and machine
numbers in their schemas, come from the company (``companies/<name>/company.yaml``).

Tools never raise on bad input from the LLM. They return ``{"error": ...}`` so
the model can correct itself or tell the user, instead of crashing the turn.
"""
from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from functions.adapters import JsonAdapter, ShopFloorAdapter, make_adapter
from functions.company import ALL_TOOLS, Company, default_company
from functions.knowledge import KnowledgeBase

SEVERITIES = ("info", "warning", "critical")
PRIORITIES = ("low", "medium", "high")


def build_schemas(
    line_ids: list[int], machine_ids: list[int], tools: tuple[str, ...] = ALL_TOOLS, documents: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Tool schemas in a neutral format: {name, description, parameters (JSON Schema)}.

    Line and machine ranges come from the plant data, so a plant with 3 lines gets
    ``maximum: 3``. The converters below adapt the list to the Ollama and Anthropic formats.
    """
    l_lo, l_hi = min(line_ids, default=1), max(line_ids, default=1)
    m_lo, m_hi = min(machine_ids, default=1), max(machine_ids, default=1)
    line = {"type": "integer", "minimum": l_lo, "maximum": l_hi, "description": f"Line number {l_lo}-{l_hi}"}
    machine = {"type": "integer", "minimum": m_lo, "maximum": m_hi, "description": f"Machine number {m_lo}-{m_hi}"}
    docs = f" Documents: {', '.join(documents)}." if documents else ""
    schemas = [
        {
            "name": "get_line_status",
            "description": (
                "Get the current status of one production line: running/degraded/stopped/"
                "maintenance, output vs. target per hour, OEE, and the status of each machine."
            ),
            "parameters": {
                "type": "object",
                "properties": {"line_id": line},
                "required": ["line_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_alarms",
            "description": (
                "List currently active alarms, newest first. Optionally filter by line and/or "
                "severity. Without filters, returns all active alarms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "line_id": dict(line, description="Only alarms on this line"),
                    "severity": {
                        "type": "string",
                        "enum": list(SEVERITIES),
                        "description": "Only alarms with exactly this severity",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "create_ticket",
            "description": (
                "Create a maintenance ticket for a machine. Changes data: the assistant must "
                "confirm with the user before calling it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_id": machine,
                    "description": {"type": "string", "minLength": 3, "description": "What is wrong, in the user's words"},
                    "priority": {"type": "string", "enum": list(PRIORITIES), "description": "Default: medium"},
                },
                "required": ["machine_id", "description"],
                "additionalProperties": False,
            },
        },
        {
            "name": "get_machine_telemetry",
            "description": (
                "Get the latest sensor values of one machine: air and process temperature, "
                "speed, torque, power, tool wear, plus failures and warnings derived from them. "
                "Use it for questions about temperature, speed, load, tool wear or why a machine "
                "is in trouble."
            ),
            "parameters": {
                "type": "object",
                "properties": {"machine_id": machine},
                "required": ["machine_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ask_knowledge",
            "description": (
                "Search the company's own documents (handbooks, SOPs, safety rules, product "
                "sheets). Use it for how-to and safety questions and to explain alarm codes: "
                "what an alarm like E-204 means and how to fix it, lockout before opening a "
                "machine, cleaning, changeovers, protective equipment, who to call. Returns "
                "document sections with their source." + docs
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "minLength": 2, "description": "The user's question in their words, including any alarm code"},
                    "language": {"type": "string", "enum": ["de", "en"], "description": "Reply language: document text comes back in it if the document has it"},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    ]
    return [s for s in schemas if s["name"] in tools]


def openai_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Schemas in the OpenAI / Ollama ``tools=[...]`` format."""
    return [{"type": "function", "function": s} for s in schemas]


def anthropic_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Schemas in the Anthropic Messages API format."""
    return [
        {"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
        for s in schemas
    ]


class ToolError(ValueError):
    pass


@lru_cache(maxsize=8)
def knowledge_base(docs_dir: Path) -> KnowledgeBase:
    """Documents are static while the app runs: index each folder once per process."""
    return KnowledgeBase(docs_dir)


def _int(args: dict, key: str, lo: int, hi: int, required: bool = True) -> int | None:
    val = args.get(key)
    if val is None:
        if required:
            raise ToolError(f"missing required argument '{key}'")
        return None
    # LLMs sometimes send numbers as strings ("2") or floats (2.0)
    try:
        num = float(val)
    except (TypeError, ValueError):
        raise ToolError(f"'{key}' must be an integer, got {val!r}") from None
    if not num.is_integer():
        raise ToolError(f"'{key}' must be an integer, got {val!r}")
    num = int(num)
    if not lo <= num <= hi:
        raise ToolError(f"'{key}' must be between {lo} and {hi}, got {num}")
    return num


def _enum(args: dict, key: str, allowed: tuple[str, ...], default: str | None = None) -> str | None:
    val = args.get(key)
    if val is None:
        return default
    val = str(val).strip().lower()
    if val not in allowed:
        raise ToolError(f"'{key}' must be one of {list(allowed)}, got {val!r}")
    return val


class ShopFloor:
    """The tools of one company, over its data adapter and documents.

    ``ShopFloor()`` is the default company; ``ShopFloor(data)`` uses the given mock
    data (tests); ``ShopFloor.for_company(load_company("muster_feinkost"))`` another plant.
    """

    def __init__(
        self,
        data: dict[str, Any] | None = None,
        now: Callable[[], datetime] = datetime.now,
        *,
        company: Company | None = None,
        adapter: ShopFloorAdapter | None = None,
        knowledge: KnowledgeBase | None = None,
    ) -> None:
        self.company = company or default_company()
        if adapter is None:
            if data is not None:
                tel = self.company.data.get("telemetry")
                adapter = JsonAdapter(data, self.company.path(tel) if tel else None)
            else:
                adapter = make_adapter(self.company)
        self.adapter = adapter
        self._knowledge = knowledge
        self._now = now
        available: dict[str, Callable[..., dict[str, Any]]] = {
            "get_line_status": self.get_line_status,
            "list_alarms": self.list_alarms,
            "create_ticket": self.create_ticket,
            "get_machine_telemetry": self.get_machine_telemetry,
            "ask_knowledge": self.ask_knowledge,
        }
        self.tools = {name: fn for name, fn in available.items() if name in self.company.tools}
        self.line_ids = sorted(line["id"] for line in adapter.lines())
        self.machine_ids = sorted(m["id"] for m in adapter.machines())
        docs = None
        if "ask_knowledge" in self.tools:
            docs = sorted({s.doc.split("/")[-1].replace("_", " ") for s in self.knowledge.sections})[:8]
        self.schemas = build_schemas(self.line_ids, self.machine_ids, tuple(self.tools), docs)

    @classmethod
    def for_company(cls, company: Company, now: Callable[[], datetime] = datetime.now) -> "ShopFloor":
        return cls(company=company, now=now)

    @property
    def knowledge(self) -> KnowledgeBase:
        if self._knowledge is None:
            if self.company.docs_dir is None:
                raise ToolError("this company has no document folder")
            self._knowledge = knowledge_base(self.company.docs_dir)
        return self._knowledge

    @property
    def data(self) -> dict[str, Any]:
        """The raw mock snapshot (JsonAdapter only; tests and the demo UI)."""
        return self.adapter.data  # type: ignore[attr-defined]

    def recent_tickets(self, n: int = 5) -> list[dict[str, Any]]:
        return self.adapter.tickets()[-n:]

    # --- lookups -----------------------------------------------------------
    @staticmethod
    def _range(ids: list[int]) -> tuple[int, int]:
        return (ids[0], ids[-1]) if ids else (1, 1)

    def _machine(self, machine_id: int) -> dict[str, Any]:
        for m in self.adapter.machines():
            if m["id"] == machine_id:
                return m
        raise ToolError(f"machine {machine_id} does not exist")

    def _line(self, line_id: int) -> dict[str, Any]:
        for line in self.adapter.lines():
            if line["id"] == line_id:
                return line
        raise ToolError(f"line {line_id} does not exist")

    # --- tools -------------------------------------------------------------
    def get_line_status(self, line_id: Any = None) -> dict[str, Any]:
        line = self._line(_int({"line_id": line_id}, "line_id", *self._range(self.line_ids)))
        active = [a for a in self.adapter.alarms() if a["active"] and a["line_id"] == line["id"]]
        return {
            "line_id": line["id"],
            "name": line["name"],
            "status": line["status"],
            "output_per_hour": line["output_per_hour"],
            "target_per_hour": line["target_per_hour"],
            "oee": line["oee"],
            "machines": [
                {"id": m["id"], "name": m["name"], "status": m["status"]}
                for m in map(self._machine, line["machines"])
            ],
            "active_alarms": len(active),
        }

    def list_alarms(self, line_id: Any = None, severity: Any = None) -> dict[str, Any]:
        args = {"line_id": line_id, "severity": severity}
        lid = _int(args, "line_id", *self._range(self.line_ids), required=False)
        sev = _enum(args, "severity", SEVERITIES)
        alarms = [
            a for a in self.adapter.alarms()
            if a["active"] and (lid is None or a["line_id"] == lid) and (sev is None or a["severity"] == sev)
        ]
        alarms.sort(key=lambda a: a["raised_at"], reverse=True)
        return {
            "filters": {"line_id": lid, "severity": sev},
            "count": len(alarms),
            # No record IDs ("A-1004"): useless by voice, and the model read them out (Day 8).
            "alarms": [
                {k: a[k] for k in ("code", "machine_id", "line_id", "severity", "message_de", "message_en", "raised_at")}
                for a in alarms
            ],
        }

    def create_ticket(self, machine_id: Any = None, description: Any = None, priority: Any = None) -> dict[str, Any]:
        args = {"machine_id": machine_id, "priority": priority}
        machine = self._machine(_int(args, "machine_id", *self._range(self.machine_ids)))
        desc = (description or "").strip() if isinstance(description, str) else ""
        if len(desc) < 3:
            raise ToolError("'description' must be a short text describing the problem")
        prio = _enum(args, "priority", PRIORITIES, default="medium")

        tickets = self.adapter.tickets()
        next_no = max((int(t["id"].split("-")[1]) for t in tickets), default=0) + 1
        ticket = {
            "id": f"T-{next_no:04d}",
            "machine_id": machine["id"],
            "description": desc,
            "priority": prio,
            "status": "open",
            "created_at": self._now().isoformat(timespec="seconds"),
        }
        ticket = self.adapter.add_ticket(ticket)
        return {"created": True, "ticket": ticket, "machine_name": machine["name"]}

    def get_machine_telemetry(self, machine_id: Any = None) -> dict[str, Any]:
        machine = self._machine(_int({"machine_id": machine_id}, "machine_id", *self._range(self.machine_ids)))
        return self.adapter.machine_telemetry(machine)

    def ask_knowledge(self, question: Any = None, language: Any = None) -> dict[str, Any]:
        if not isinstance(question, str):
            raise ToolError("'question' must be a short text")
        lang = _enum({"language": language}, "language", ("de", "en"))
        return self.knowledge.search(question, lang)

    # --- dispatch ----------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Run a tool by name. Arguments may be a dict or a JSON string (as LLMs return them)."""
        fn = self.tools.get(name)
        if fn is None:
            return {"error": f"unknown tool '{name}'", "available": list(self.tools)}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return {"error": f"arguments are not valid JSON: {e.msg}"}
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            return {"error": "arguments must be a JSON object"}

        allowed = set(next(s for s in self.schemas if s["name"] == name)["parameters"]["properties"])
        unknown = set(arguments) - allowed
        if unknown:
            return {"error": f"unknown argument(s) {sorted(unknown)} for '{name}'", "allowed": sorted(allowed)}
        try:
            return fn(**arguments)
        except ToolError as e:
            return {"error": str(e)}

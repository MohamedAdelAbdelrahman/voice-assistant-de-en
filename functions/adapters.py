"""Data adapters: where the shop-floor tools get their data from.

The tools (``functions/tools.py``) validate arguments, filter and shape results for
speech. They read and write plant data only through this small interface, so a real
plant can connect its own systems without touching the tools or the LLM side:

    lines()                  production lines: id, name, status, output/target per hour, oee, machine ids
    machines()               machines: id, name, line_id, status
    alarms()                 alarms: code, machine_id, line_id, severity, message_de/_en, raised_at, active
    tickets()                maintenance tickets: id, machine_id, description, priority, status, created_at
    add_ticket(ticket)       store a new ticket and return it as stored
    machine_telemetry(m)     latest sensor values of one machine (see ``functions/telemetry.py``)

``JsonAdapter`` is the mock used in the demo: a JSON snapshot loaded into memory
(new tickets are kept in memory only, so every run starts from the same state).
A plant would write e.g. an ``MesAdapter`` that calls its MES/ERP REST API, or an
``OpcUaAdapter`` that reads machine states and sensor values from OPC UA nodes,
and name it in ``company.yaml`` under ``data.adapter``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

from functions.telemetry import Telemetry

if TYPE_CHECKING:
    from functions.company import Company


@runtime_checkable
class ShopFloorAdapter(Protocol):
    def lines(self) -> list[dict[str, Any]]: ...
    def machines(self) -> list[dict[str, Any]]: ...
    def alarms(self) -> list[dict[str, Any]]: ...
    def tickets(self) -> list[dict[str, Any]]: ...
    def add_ticket(self, ticket: dict[str, Any]) -> dict[str, Any]: ...
    def machine_telemetry(self, machine: dict[str, Any]) -> dict[str, Any]: ...


class JsonAdapter:
    """Mock MES: ``shopfloor.json`` (+ optional ``telemetry.json``) held in memory."""

    def __init__(self, data: dict[str, Any] | Path | str, telemetry: dict[str, Any] | Path | str | None = None) -> None:
        if isinstance(data, (str, Path)):
            data = json.loads(Path(data).read_text(encoding="utf-8"))
        self.data = copy.deepcopy(data)
        if isinstance(telemetry, (str, Path)):
            telemetry = json.loads(Path(telemetry).read_text(encoding="utf-8"))
        self.telemetry = Telemetry(telemetry) if telemetry is not None else None

    def lines(self) -> list[dict[str, Any]]:
        return self.data["lines"]

    def machines(self) -> list[dict[str, Any]]:
        return self.data["machines"]

    def alarms(self) -> list[dict[str, Any]]:
        return self.data["alarms"]

    def tickets(self) -> list[dict[str, Any]]:
        return self.data["tickets"]

    def add_ticket(self, ticket: dict[str, Any]) -> dict[str, Any]:
        self.data["tickets"].append(ticket)
        return ticket

    def machine_telemetry(self, machine: dict[str, Any]) -> dict[str, Any]:
        if self.telemetry is None:
            return {"machine_id": machine["id"], "name": machine["name"], "error": "no sensor data for this plant"}
        return self.telemetry.reading(machine)


def _json_adapter(company: Company, cfg: dict[str, Any]) -> JsonAdapter:
    if "shopfloor" not in cfg:
        raise ValueError(f"{company.key}: data.shopfloor (path to the JSON snapshot) is required for the json adapter")
    telemetry = company.path(cfg["telemetry"]) if cfg.get("telemetry") else None
    return JsonAdapter(company.path(cfg["shopfloor"]), telemetry)


# Adapter name in company.yaml -> factory. Register a real plant's adapter here.
ADAPTERS: dict[str, Callable[[Company, dict[str, Any]], ShopFloorAdapter]] = {
    "json": _json_adapter,
}


def make_adapter(company: Company) -> ShopFloorAdapter:
    cfg = dict(company.data)
    name = cfg.pop("adapter", "json")
    if name not in ADAPTERS:
        raise ValueError(f"{company.key}: unknown data adapter {name!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[name](company, cfg)

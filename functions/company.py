"""Company profile: ``companies/<name>/company.yaml`` plus its documents and data.

A new plant is set up by adding a folder, not by changing code:

    companies/<name>/
      company.yaml      names, languages, enabled tools, data source, STT vocabulary
      docs/             SOPs, handbooks, safety rules, product sheets (.md, .txt, .pdf)
      data/             data for the adapter, e.g. the mock shop-floor JSON

Paths in ``company.yaml`` are relative to the company folder. The company used by
default is ``muster_metall``; set ``--company`` or the ``COMPANY`` environment
variable to pick another one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPANIES_DIR = ROOT / "companies"
DEFAULT_COMPANY = "muster_metall"

ALL_TOOLS = ("get_line_status", "list_alarms", "create_ticket", "get_machine_telemetry", "ask_knowledge")
LANGS = ("de", "en")


class CompanyError(ValueError):
    pass


@dataclass
class Company:
    key: str
    name: str
    assistant_name: str
    industry: str
    folder: Path
    languages: tuple[str, ...] = LANGS
    tools: tuple[str, ...] = ALL_TOOLS
    docs_dir: Path | None = None
    data: dict[str, Any] = field(default_factory=dict)
    vocabulary: dict[str, list[str]] = field(default_factory=dict)
    contact: dict[str, str] = field(default_factory=dict)
    glossary: dict[str, str] = field(default_factory=dict)

    def path(self, rel: str) -> Path:
        return (self.folder / rel).resolve()

    def stt_prompts(self) -> dict[str, str] | None:
        """Whisper ``initial_prompt`` per language from the vocabulary list.

        Spelling out machine and product names makes Whisper write them correctly
        ("Wartungsticket", not "Wartungsspecket"; see Day 8).
        """
        prompts = {lang: ", ".join(words) + "." for lang, words in self.vocabulary.items() if words}
        return prompts or None


def _as_list(value: Any, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise CompanyError(f"'{key}' must be a list of strings")
    return value


def load_company(name_or_path: str | Path | None = None) -> Company:
    """Load a company by folder name (``muster_feinkost``) or by path to its folder or yaml."""
    name_or_path = name_or_path or os.environ.get("COMPANY") or DEFAULT_COMPANY
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml"):
        yml = p
    elif p.is_dir():
        yml = p / "company.yaml"
    else:
        yml = COMPANIES_DIR / str(name_or_path) / "company.yaml"
    if not yml.is_file():
        known = ", ".join(list_companies()) or "none"
        raise CompanyError(f"no company config at {yml} (known companies: {known})")
    raw = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise CompanyError(f"{yml}: expected a mapping at the top level")
    folder = yml.resolve().parent

    for key in ("name", "assistant_name"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise CompanyError(f"{yml}: '{key}' is required")
    languages = tuple(_as_list(raw.get("languages", list(LANGS)), "languages"))
    if not languages or set(languages) - set(LANGS):
        raise CompanyError(f"{yml}: 'languages' must be a non-empty subset of {list(LANGS)}")
    tools = tuple(_as_list(raw.get("tools", list(ALL_TOOLS)), "tools"))
    unknown = set(tools) - set(ALL_TOOLS)
    if unknown:
        raise CompanyError(f"{yml}: unknown tool(s) {sorted(unknown)}; available: {list(ALL_TOOLS)}")

    docs = raw.get("documents")
    docs_dir = (folder / docs).resolve() if docs else None
    if "ask_knowledge" in tools and (docs_dir is None or not docs_dir.is_dir()):
        raise CompanyError(f"{yml}: 'ask_knowledge' is enabled but the document folder {docs_dir} does not exist")

    vocab_raw = raw.get("vocabulary") or {}
    vocabulary = {lang: _as_list(vocab_raw.get(lang), f"vocabulary.{lang}") for lang in languages}
    contact = {k: str(v) for k, v in (raw.get("contact") or {}).items()}
    glossary = {str(k): str(v) for k, v in (raw.get("glossary") or {}).items()}

    return Company(
        key=folder.name,
        name=raw["name"].strip(),
        assistant_name=raw["assistant_name"].strip(),
        industry=str(raw.get("industry", "")).strip(),
        folder=folder,
        languages=languages,
        tools=tools,
        docs_dir=docs_dir,
        data=dict(raw.get("data") or {"adapter": "json"}),
        vocabulary=vocabulary,
        contact=contact,
        glossary=glossary,
    )


@lru_cache(maxsize=None)
def default_company() -> Company:
    return load_company(DEFAULT_COMPANY)


def list_companies() -> list[str]:
    if not COMPANIES_DIR.is_dir():
        return []
    return sorted(p.parent.name for p in COMPANIES_DIR.glob("*/company.yaml"))

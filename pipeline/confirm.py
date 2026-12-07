"""Confirmation before data-changing actions (Day 9).

When the LLM asks for ``create_ticket``, the live app does not run it. The turn
ends (see ``execute_tool``) and the app reads the ticket back to the user with a
fixed sentence built here, not by the LLM:

    "Soll ich das Ticket anlegen? Maschine 4, Priorität hoch: Spindel überhitzt."

The user answers by voice ("ja" / "nein", "yes" / "cancel") or with a button.
Only an explicit yes creates the ticket. Reading the description back also
catches the Day 3 problem: when the user gave no description, the 3B model
invents one, and now the user hears it before anything is saved.

Everything here is deterministic, so it is fast (no LLM round) and testable.
"""
from __future__ import annotations

import re
from typing import Any

PRIORITY_WORDS = {
    "de": {"low": "niedrig", "medium": "mittel", "high": "hoch"},
    "en": {"low": "low", "medium": "medium", "high": "high"},
}

# Matched on whole words, case-insensitive, in either language: a one-word "Ja" is
# sometimes transcribed as English ("Yeah") and vice versa. A no wins over a yes
# ("ja, nein, doch nicht" / "yes, no, cancel"), so a mixed answer never creates anything.
_NO = re.compile(
    r"\b(nein|nee|nö|nicht|kein|keins|keine|abbrechen|abbruch|stopp?|lass|vergiss|"
    r"no|nope|not|don'?t|cancel\w*|abort|never\s?mind|wait)\b",
    re.IGNORECASE,
)
_YES = re.compile(
    r"\b(ja|jawohl|jo|jep|genau|richtig|korrekt|passt|gerne?|bitte|okay|ok|mach|machs|macht|mach's|leg|anlegen|best[äa]tig\w*|"
    r"yes|yeah|yep|yup|sure|correct|right|confirm\w*|go\s+ahead|do\s+it|please|create\s+it|affirmative)\b",
    re.IGNORECASE,
)
# A confirmation is short. "Ja, und wie läuft Linie 2?" is a new question, not an answer.
MAX_ANSWER_WORDS = 6


def parse_yes_no(text: str) -> bool | None:
    """True for a clear yes, False for a clear no, None if the text is something else."""
    words = re.findall(r"[\w'-]+", text)
    if not words or len(words) > MAX_ANSWER_WORDS:
        return None
    if _NO.search(text):
        return False
    if _YES.search(text):
        return True
    return None


def _lang(language: str) -> str:
    return language if language in PRIORITY_WORDS else "en"


def confirmation_question(name: str, args: dict[str, Any], language: str) -> str:
    """The sentence the app speaks before a data-changing tool runs."""
    lang = _lang(language)
    if name != "create_ticket":
        return {"de": "Soll ich das wirklich ausführen?", "en": "Shall I really do that?"}[lang]
    prio = PRIORITY_WORDS[lang].get(str(args.get("priority") or "medium"), PRIORITY_WORDS[lang]["medium"])
    desc = str(args.get("description") or "").strip().rstrip(".")
    machine = args.get("machine_id", "?")
    if lang == "de":
        return f"Soll ich das Ticket anlegen? Maschine {machine}, Priorität {prio}: {desc}."
    return f"Shall I create the ticket? Machine {machine}, {prio} priority: {desc}."


def action_done(name: str, out: dict[str, Any], language: str) -> str:
    """Spoken result after the user said yes and the tool ran."""
    lang = _lang(language)
    if "error" in out:
        return {"de": f"Das hat nicht geklappt: {out['error']}.", "en": f"That didn't work: {out['error']}."}[lang]
    if name == "create_ticket" and out.get("ticket"):
        t = out["ticket"]
        number = t["id"].split("-")[-1].lstrip("0") or "0"  # "T-0043" is read as "Ticket 43"
        return {"de": f"Ticket {number} für Maschine {t['machine_id']} ist angelegt.",
                "en": f"Ticket {number} for machine {t['machine_id']} is created."}[lang]
    return {"de": "Erledigt.", "en": "Done."}[lang]


def action_cancelled(language: str) -> str:
    return {"de": "Okay, ich lege kein Ticket an.", "en": "Okay, no ticket was created."}[_lang(language)]

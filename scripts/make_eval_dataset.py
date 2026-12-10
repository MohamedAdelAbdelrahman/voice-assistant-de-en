"""Write ``eval/dataset.jsonl``: the 60 test sentences and what the assistant should do.

The sentences live here (not hand-edited JSONL) so every item gets the same
fields and the file can be regenerated. Each language has 30 items:

* 24 tool questions: 5 line status, 5 alarms, 4 tickets, 5 telemetry, 5 handbook
* 3 interpreter sentences with a reference translation (scored on Day 11)
* 3 general or out-of-scope questions (scored once general chat exists, Day 10)

Fields:
  id, lang, audio      item ID, spoken language, WAV path (16 kHz mono)
  text                 reference transcript (for WER)
  mode                 "assistant" or "interpreter": which mode the item is run in
  route                tool | interpreter | general | out_of_scope
  function             expected tool, or null
  args                 arguments that must match exactly
  free_args            arguments that are free text: they must be present, any value
  section              ask_knowledge only: the document section that must be retrieved
  reference            interpreter only: the reference translation (for chrF)

Usage:  python scripts/make_eval_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "dataset.jsonl"


def line(n): return ("get_line_status", {"line_id": n})
def alarms(**kw): return ("list_alarms", kw)
def ticket(m, prio): return ("create_ticket", {"machine_id": m, "priority": prio})
def tele(m): return ("get_machine_telemetry", {"machine_id": m})
def manual(section): return ("ask_knowledge", section)
def interp(reference): return ("interpreter", reference)


GENERAL = ("general", None)
OUT_OF_SCOPE = ("out_of_scope", None)

ITEMS = {
    "de": [
        ("Wie ist der Status von Linie 2?", line(2)),
        ("Läuft Linie 4 gerade normal?", line(4)),
        ("Was ist mit Linie 3 los, warum steht die?", line(3)),
        ("Wie hoch ist die OEE auf Linie 1?", line(1)),
        ("Wie viele Teile pro Stunde schafft Linie 5 gerade?", line(5)),
        ("Welche Alarme sind gerade aktiv?", alarms()),
        ("Gibt es kritische Alarme?", alarms(severity="critical")),
        ("Zeig mir die Alarme auf Linie 3.", alarms(line_id=3)),
        ("Gibt es Warnungen auf Linie 2?", alarms(line_id=2, severity="warning")),
        ("Hat Linie 1 irgendwelche Alarme?", alarms(line_id=1)),
        ("Erstelle ein Wartungsticket für Maschine 7, die Spindel ist überhitzt.", ticket(7, "high")),
        ("Leg bitte ein Ticket für Maschine 2 an, die Presse macht komische Geräusche.", ticket(2, "medium")),
        ("Ticket für Maschine 9 mit hoher Priorität: Der Trockenofen heizt nicht mehr.", ticket(9, "high")),
        ("Mach ein Ticket für Maschine 12, der Schrauber zieht nicht richtig an. Priorität niedrig.", ticket(12, "low")),
        ("Wie heiß ist Maschine 4 gerade?", tele(4)),
        ("Wie stark ist das Werkzeug an Maschine 3 verschlissen?", tele(3)),
        ("Mit welcher Drehzahl läuft Maschine 8?", tele(8)),
        ("Wie hoch ist das Drehmoment an Maschine 10?", tele(10)),
        ("Zeig mir die Sensorwerte von Maschine 5.", tele(5)),
        ("Was bedeutet der Alarm E-204?", manual("E-204")),
        ("Was muss ich tun, bevor ich die Maschine öffne?", manual("LOTO")),
        ("Wie setze ich den Not-Aus an Maschine 6 zurück?", manual("E-513")),
        ("Welche Schutzausrüstung brauche ich an der Schweißlinie?", manual("PPE")),
        ("Wie wechsle ich das Werkzeug an der CNC-Fräse?", manual("TOOL-CHANGE")),
        ("Die Spindel ist überhitzt, wir müssen das Lager tauschen.",
         interp("The spindle has overheated, we need to replace the bearing.")),
        ("Können Sie mir zeigen, wo der Kühlmittelfilter sitzt?",
         interp("Can you show me where the coolant filter is?")),
        ("Der Alarm E-512 kommt jeden Morgen gegen acht Uhr.",
         interp("Alarm E-512 comes up every morning at around eight o'clock.")),
        ("Was ist der Unterschied zwischen OEE und Verfügbarkeit?", GENERAL),
        ("Was ist eigentlich ein Drehmoment?", GENERAL),
        ("Bestell mir bitte neue Arbeitshandschuhe.", OUT_OF_SCOPE),
    ],
    "en": [
        ("What's the status of line 4?", line(4)),
        ("Is line 1 running at full speed?", line(1)),
        ("Why is line 5 stopped?", line(5)),
        ("What's the OEE on line 2?", line(2)),
        ("How many parts per hour is line 3 making?", line(3)),
        ("List all active alarms.", alarms()),
        ("Are there any critical alarms right now?", alarms(severity="critical")),
        ("Show me the alarms on line 2.", alarms(line_id=2)),
        ("Are there any info messages on line 4?", alarms(line_id=4, severity="info")),
        ("Does line 5 have any alarms?", alarms(line_id=5)),
        ("Create a maintenance ticket for machine 4, the spindle keeps overheating.", ticket(4, "high")),
        ("Open a ticket for machine 1, the press is leaking oil.", ticket(1, "high")),
        ("Please log a low priority ticket for machine 10, the display is flickering.", ticket(10, "low")),
        ("Make a ticket for machine 5, the deburring brush is worn out.", ticket(5, "medium")),
        ("How hot is machine 6 right now?", tele(6)),
        ("What's the tool wear on machine 3?", tele(3)),
        ("How fast is machine 1 spinning?", tele(1)),
        ("How much power is machine 9 drawing?", tele(9)),
        ("Show me the sensor readings for machine 11.", tele(11)),
        ("What does alarm E-512 mean?", manual("E-512")),
        ("What do I have to do before I open a machine?", manual("LOTO")),
        ("Who do I call if the line is down at night?", manual("ESCALATION")),
        ("What protective equipment do I need for welding?", manual("PPE")),
        ("What should I do when the machine says W-301?", manual("W-301")),
        ("The new bearing will arrive tomorrow morning.",
         interp("Das neue Lager kommt morgen früh.")),
        ("Please switch off the machine before I open the cover.",
         interp("Bitte schalten Sie die Maschine aus, bevor ich die Abdeckung öffne.")),
        ("Machine 7 needs a software update, it takes about twenty minutes.",
         interp("Maschine 7 braucht ein Software-Update, das dauert etwa zwanzig Minuten.")),
        ("What's the difference between preventive and predictive maintenance?", GENERAL),
        ("What is torque, actually?", GENERAL),
        ("Order me a new pair of safety gloves.", OUT_OF_SCOPE),
    ],
}

FREE_ARGS = {"create_ticket": ["description"], "ask_knowledge": ["question"]}


def build() -> list[dict]:
    rows = []
    for lang, items in ITEMS.items():
        assert len(items) == 30, (lang, len(items))
        for i, (text, (kind, value)) in enumerate(items, 1):
            row = {
                "id": f"{lang}_{i:02d}",
                "lang": lang,
                "audio": f"eval/audio/{lang}/{i:02d}.wav",
                "text": text,
                "mode": "interpreter" if kind == "interpreter" else "assistant",
            }
            if kind in ("interpreter", "general", "out_of_scope"):
                row |= {"route": kind, "function": None, "args": {}, "free_args": []}
                if kind == "interpreter":
                    row["reference"] = value
            elif kind == "ask_knowledge":
                row |= {"route": "tool", "function": kind, "args": {"language": lang},
                        "free_args": FREE_ARGS[kind], "section": value}
            else:
                row |= {"route": "tool", "function": kind, "args": value, "free_args": FREE_ARGS.get(kind, [])}
            rows.append(row)
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} items to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

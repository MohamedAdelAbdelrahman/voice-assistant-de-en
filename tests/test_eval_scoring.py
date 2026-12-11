"""Scoring logic of the eval (no models needed)."""
import pytest

from eval.function_accuracy import args_match, score, score_turn
from eval.latency import stage_ms, summarize
from eval.wer import normalize, score as wer_score


@pytest.mark.parametrize("text,lang,expected", [
    ("Was bedeutet der Alarm E-204?", "de", "was bedeutet der alarm e 204"),
    ("Was bedeutet der Alarm E204", "de", "was bedeutet der alarm e 204"),
    ("Was bedeutet der Alarm E 204.", "de", "was bedeutet der alarm e 204"),
    ("Der Alarm kommt gegen acht Uhr.", "de", "der alarm kommt gegen 8 uhr"),
    ("It takes about twenty minutes.", "en", "it takes about 20 minutes"),
    ("What's the OEE on line 2?", "en", "whats the oee on line 2"),
    ("Wie setze ich den Not-Aus zurück?", "de", "wie setze ich den not aus zurück"),
    ("Leg ein Ticket an", "de", "leg ein ticket an"),  # "ein" is an article, not 1
    ("1.500 Umdrehungen", "de", "1500 umdrehungen"),
])
def test_normalize(text, lang, expected):
    assert normalize(text, lang) == expected


def test_wer_per_language_uses_one_run_per_file():
    rows = [
        {"kind": "audio", "id": "de_01", "lang": "de", "rep": 0, "reference": "Linie 2 läuft", "transcript": "Linie zwei läuft"},
        {"kind": "audio", "id": "de_01", "lang": "de", "rep": 1, "reference": "Linie 2 läuft", "transcript": "something else"},
        {"kind": "audio", "id": "de_02", "lang": "de", "rep": 0, "reference": "Ticket für Maschine 7", "transcript": "Licket für Maschine 7"},
        {"kind": "audio", "id": "en_01", "lang": "en", "rep": 0, "reference": "Status of line 4", "transcript": ""},
        {"kind": "text", "id": "en_01", "lang": "en"},
    ]
    res = wer_score(rows)
    assert res["de"]["wer"] == pytest.approx(1 / 7, abs=1e-4)  # one substitution in 7 words
    assert res["de"]["perfect"] == 1 and res["de"]["files"] == 2
    assert res["en"]["wer"] == 1.0 and res["en"]["deletions"] == 4


@pytest.mark.parametrize("expected,free,actual,ok", [
    ({"line_id": 2}, [], {"line_id": 2}, True),
    ({"line_id": 2}, [], {"line_id": "2"}, True),
    ({"line_id": 2}, [], {"line_id": 3}, False),
    ({}, [], {"line_id": None, "severity": ""}, True),  # empty optional args don't count
    ({}, [], {"severity": "critical"}, False),  # an extra filter changes the answer
    ({"severity": "critical"}, [], {"severity": "Critical"}, True),
    ({"machine_id": 7, "priority": "high"}, ["description"], {"machine_id": 7, "priority": "high", "description": "Spindel überhitzt"}, True),
    ({"machine_id": 7, "priority": "high"}, ["description"], {"machine_id": 7, "priority": "high"}, False),
    ({"machine_id": 7, "priority": "high"}, ["description"], {"machine_id": 7, "priority": "high", "description": "  "}, False),
])
def test_args_match(expected, free, actual, ok):
    assert args_match(expected, free, actual) is ok


MANUAL_ITEM = {"id": "de_20", "lang": "de", "route": "tool", "function": "ask_knowledge", "text": "Was bedeutet E-204?",
               "args": {"language": "de"}, "free_args": ["question"], "section": "E-204"}


def _manual_call(source):
    return {"name": "ask_knowledge", "args": {"question": "E 204", "language": "de"},
            "result": {"sections": [{"source": source}]}}


def test_score_turn_handbook_section():
    good = score_turn(MANUAL_ITEM, {"language": "de", "tool_calls": [_manual_call("handbook.de.md#E-204")]})
    assert good == {"language": True, "function": True, "args": True, "called": ["ask_knowledge"], "section": True}
    wrong = score_turn(MANUAL_ITEM, {"language": "en", "tool_calls": [_manual_call("handbook.de.md#E-205")]})
    assert wrong["section"] is False and wrong["language"] is False


def test_score_turn_other_calls_allowed_and_missing_call():
    item = {"id": "en_01", "lang": "en", "route": "tool", "function": "get_line_status", "args": {"line_id": 4}, "free_args": []}
    both = {"language": "en", "tool_calls": [{"name": "list_alarms", "args": {}, "result": {}},
                                             {"name": "get_line_status", "args": {"line_id": 4}, "result": {}}]}
    assert score_turn(item, both)["args"] is True
    none = score_turn(item, {"language": "en", "tool_calls": []})
    assert none["function"] is False and none["args"] is False


def test_score_splits_audio_and_text_and_lists_failures():
    item = {"id": "en_01", "lang": "en", "route": "tool", "function": "get_line_status", "args": {"line_id": 4}, "free_args": [], "text": "Status of line 4"}
    rows = [
        {"kind": "audio", "id": "en_01", "lang": "en", "rep": 0, "language": "en", "transcript": "Status of line 4",
         "tool_calls": [{"name": "get_line_status", "args": {"line_id": 4}, "result": {}}]},
        {"kind": "audio", "id": "en_01", "lang": "en", "rep": 1, "language": "de", "transcript": "Status of line for",
         "tool_calls": []},
        {"kind": "text", "id": "en_01", "lang": "en", "rep": 0, "language": "en",
         "tool_calls": [{"name": "get_line_status", "args": {"line_id": 4}, "result": {}}]},
    ]
    res = score(rows, {"en_01": item})
    assert res["summary"]["audio/en"]["args"] == {"ok": 1, "n": 2, "rate": 0.5}
    assert res["summary"]["audio/en"]["language"]["ok"] == 1
    assert "language" not in res["summary"]["text/en"]  # text runs get the language given
    assert res["summary"]["text/en"]["args"]["rate"] == 1.0
    assert [(f["id"], f["kind"], f["rep"]) for f in res["failures"]] == [("en_01", "audio", 1)]


def test_stage_times_add_up_from_end_of_speech():
    rec = {"kind": "audio", "lang": "de", "eos_wait_ms": 500, "vad_ms": 20, "stt_ms": 3000,
           "first_token_ms": 1500, "first_audio_ms": 2000, "spoken_ms": 4000}
    assert stage_ms(rec) == {"eos_wait": 500, "vad_trim": 20, "stt": 3000, "llm_first_token": 5020,
                             "first_audio": 5520, "total": 7520}
    stt_only = {"kind": "audio", "lang": "de", "eos_wait_ms": 500, "vad_ms": 20, "stt_ms": 3000}
    assert set(stage_ms(stt_only)) == {"eos_wait", "vad_trim", "stt"}


def test_summarize_percentiles_per_language():
    rows = [{"kind": "audio", "lang": "en", "eos_wait_ms": 500, "vad_ms": 10, "stt_ms": float(s)} for s in range(1, 101)]
    rows.append({"kind": "text", "lang": "en"})
    res = summarize(rows)
    assert res["all"]["stt"]["n"] == 100 and res["en"]["stt"]["p50"] == pytest.approx(50.5)
    assert res["all"]["stt"]["p95"] == pytest.approx(95.05)
    assert list(res["all"]) == ["eos_wait", "vad_trim", "stt"]


def test_baseline_report_builds():
    from eval.baseline import build

    cfg = {"stt_model": "small", "beam_size": 5, "silence_ms": 500, "llm_model": "qwen2.5:3b"}
    dataset, rows = {}, []
    for lang, line in (("de", 2), ("en", 4)):
        i = f"{lang}_01"
        dataset[i] = {"id": i, "lang": lang, "route": "tool", "function": "get_line_status",
                      "args": {"line_id": line}, "free_args": [], "text": f"Status Linie {line}"}
        call = [{"name": "get_line_status", "args": {"line_id": line}, "result": {}}]
        for rep in range(2):
            rows.append({"kind": "audio", "id": i, "lang": lang, "rep": rep, "config": cfg,
                         "reference": f"Status Linie {line}", "transcript": f"Status Linie {line}",
                         "language": lang, "speech_s": 1.5, "cut_early": False, "lost_speech_s": 0.0,
                         "eos_wait_ms": 512, "vad_ms": 15, "stt_ms": 900, "first_token_ms": 500,
                         "first_audio_ms": 600, "spoken_ms": 1500, "tool_calls": call, "answer": "OK."})
        rows.append({"kind": "text", "id": i, "lang": lang, "rep": 0, "language": lang, "tool_calls": call})
    text = "\n".join(build(rows, dataset))
    assert "| **First audio** | 2.03 s | 2.03 s |" in text
    assert "not reached** (0 of 4 runs under 2.0 s)" in text
    assert "| Right tool + arguments | 100% (2/2) | 100% (2/2) | 100% (1/1) | 100% (1/1) |" in text


def test_summarize_keeps_interpreter_turns_apart():
    base = {"kind": "audio", "lang": "de", "eos_wait_ms": 1000, "vad_ms": 10, "stt_ms": 3000,
            "first_token_ms": 500, "first_audio_ms": 900, "spoken_ms": 2000}
    rows = [{**base, "route": "tool"}, {**base, "route": "interpreter", "first_audio_ms": 400}]
    res = summarize(rows)
    assert res["all"]["stt"]["n"] == 2 and res["all"]["first_audio"]["n"] == 1
    assert res["interpreter"]["first_audio"]["p50"] == pytest.approx(4410)
    assert res["route:tool"]["first_audio"]["n"] == 1


def test_interpreter_scores():
    from eval.interpreter import chrf, kept, protected_tokens, term_hits

    assert protected_tokens("Alarm E-512 an Maschine 7, TZ 210 läuft 3,5 Stunden") == ["E512", "TZ210", "7", "3,5"]
    assert kept("Der Alarm E-512 an Maschine 7.", "Alarm E512 on machine seven.") == (1, 2)
    assert kept("knapp unter 40.000 Einwohner", "just under 40,000 people") == (1, 1)
    assert term_hits("Das Spindellager ist defekt", ["Spindel", "Lager", "Not-Aus"]) == (2, 3)
    assert term_hits("Press the emergency-stop", ["emergency stop"]) == (1, 1)
    assert chrf(["The spindle is hot."], ["The spindle is hot."]) == 100.0
    assert chrf(["Die Spindel"], ["The spindle is hot."]) < 50

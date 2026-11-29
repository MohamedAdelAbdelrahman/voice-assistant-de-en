"""Sentence splitting for streamed LLM output."""
import pytest

from pipeline.sentences import SentenceSplitter, clean_for_speech, split_stream


def chars(text):
    """Worst case for streaming: one character per delta."""
    return list(text)


def split(text, chunked=True):
    return list(split_stream(chars(text) if chunked else [text]))


@pytest.mark.parametrize("chunked", [True, False])
def test_basic_split(chunked):
    assert split("Linie 2 läuft. Die OEE liegt bei 87 Prozent.", chunked) == [
        "Linie 2 läuft.", "Die OEE liegt bei 87 Prozent."]


@pytest.mark.parametrize("text", [
    "Prüfe z. B. den Kühlmittelstand und die Pumpe.",
    "Prüfe z.B. den Kühlmittelstand und die Pumpe.",
    "Das ist d. h. ein Wartungsfall.",
    "Maschine Nr. 7 steht still.",
    "Der Druck liegt bei ca. 5 bar.",
    "Der Druck liegt bei 3.5 bar.",
    "Schicht beginnt um 12.30 Uhr.",
    "Die Wartung ist am 3. Dezember geplant.",
    "Check e.g. the coolant level first.",
    "Machine No. 7 is down.",
    "Pressure is approx. 5 bar.",
    "Siehe Abschnitt E-204 im Handbuch.",
])
def test_kept_intact(text):
    assert split(text) == [text]


def test_ordinal_vs_sentence_end_after_number():
    assert split("Die Störung ist an Linie 7. Sie steht seit zehn Minuten.") == [
        "Die Störung ist an Linie 7.", "Sie steht seit zehn Minuten."]


def test_no_as_word_still_ends_sentence():
    assert split("The answer is no. Line 2 is fine.") == ["The answer is no.", "Line 2 is fine."]


def test_question_and_exclamation():
    assert split("Welche Linie meinst du? Bitte nenne die Nummer!") == [
        "Welche Linie meinst du?", "Bitte nenne die Nummer!"]
    # "?" ends a sentence even before a lowercase word
    assert split("Is it line 2? or line 3?") == ["Is it line 2?", "or line 3?"]


def test_closing_quote_and_ellipsis_stay_with_sentence():
    assert split('Der Alarm lautet "Spindel zu heiß." Bitte prüfen.') == [
        'Der Alarm lautet "Spindel zu heiß."', "Bitte prüfen."]
    assert split("Moment... Linie 2 läuft.") == ["Moment...", "Linie 2 läuft."]


def test_waits_for_next_word_before_cutting():
    s = SentenceSplitter()
    assert s.feed("Maschine Nr.") == []
    assert s.feed(" ") == []
    assert s.feed("7 steht. ") == []  # can't tell yet whether "steht." ends it
    assert s.feed("Bitte") == ["Maschine Nr. 7 steht."]
    assert s.flush() == ["Bitte"]


def test_first_sentence_available_before_stream_ends():
    s = SentenceSplitter()
    out = []
    for d in ["Linie 2 ", "läuft. ", "Die ", "OEE ", "liegt ", "bei 87 Prozent."]:
        out.append(s.feed(d))
    assert out[2] == ["Linie 2 läuft."]
    assert s.flush() == ["Die OEE liegt bei 87 Prozent."]


def test_markdown_and_lists_are_cleaned():
    text = "Aktive Alarme:\n- **E-204** an Maschine 3\n1. Maschine stoppen\n2. Kühlung prüfen"
    assert split(text) == ["Aktive Alarme:", "E-204 an Maschine 3", "Maschine stoppen", "Kühlung prüfen"]


def test_run_on_sentence_is_cut_at_comma():
    long = "Erst die Maschine stoppen, " * 12 + "dann prüfen."
    parts = split(long)
    assert len(parts) >= 2
    assert all(len(p) <= 220 for p in parts)
    assert " ".join(parts) == clean_for_speech(long)


def test_empty_and_punctuation_only():
    assert split("") == []
    assert split("  \n ** \n") == []


def test_clean_for_speech():
    assert clean_for_speech("## Titel\n**fett**  und `code`") == "Titel fett und code"

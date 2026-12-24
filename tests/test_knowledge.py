from pathlib import Path

import pytest

from functions.company import load_company
from functions.knowledge import (
    LANGS, KnowledgeBase, guess_language, knowledge_intent, load_sections, normalize_codes, parse_markdown,
    parse_text, safety_intent, tokenize,
)
from functions.tools import ShopFloor

METALL_DOCS = load_company("muster_metall").docs_dir
FEINKOST = load_company("muster_feinkost")


@pytest.fixture(scope="module")
def manual():
    return KnowledgeBase(METALL_DOCS)


@pytest.fixture(scope="module")
def food():
    return KnowledgeBase(FEINKOST.docs_dir)


def top(kb, q, lang=None):
    r = kb.search(q, lang)
    assert r["found"], r
    return r["sections"][0]["source"].split("#")[1]


def test_both_languages_have_the_same_sections():
    sections = load_sections(METALL_DOCS)
    assert len(sections) >= 10
    for s in sections:
        assert set(s.text) == set(LANGS), s.id
        for lang in LANGS:
            assert s.title[lang] and len(s.text[lang]) > 40 and s.keywords[lang], (s.id, lang)
            assert "Keywords" not in s.text[lang] and "Stichwörter" not in s.text[lang]
            assert s.files[lang] == f"handbook.{lang}.md"


def test_every_alarm_code_in_the_mock_data_has_a_section():
    for company in ("muster_metall", "muster_feinkost"):
        shop = ShopFloor.for_company(load_company(company))
        ids = {s.id for s in shop.knowledge.sections}
        codes = {a["code"] for a in shop.data["alarms"]}
        assert codes <= ids, company


@pytest.mark.parametrize("spoken", ["E-204", "E204", "e 204", "E-2-0-4", "e 2 0 4"])
def test_alarm_code_spellings_from_stt(spoken):
    assert normalize_codes(f"Was bedeutet {spoken}?") == "Was bedeutet E-204?"


@pytest.mark.parametrize("question,expected", [
    ("Was bedeutet E 204?", "E-204"),
    ("what does alarm e513 mean", "E-513"),
    ("Wie sperre ich eine Maschine ab, bevor ich sie öffne?", "LOTO"),
    ("What do I have to do before I open a machine?", "LOTO"),
    ("How do I change the tool on the CNC mill?", "TOOL-CHANGE"),
    ("Die Gasflasche am Schweißroboter ist leer, was tun?", "E-512"),
    ("Spindelüberhitzung an Maschine 4", "E-204"),  # compound not in the handbook
    ("Welche Schutzausrüstung brauche ich an der Presse?", "PPE"),
    ("How do I reset the emergency stop?", "E-513"),
    ("Who do I call if someone is injured?", "ESCALATION"),
    ("Hydrauliköl zu heiß", "W-150"),
])
def test_finds_the_right_section(manual, question, expected):
    assert top(manual, question) == expected


def test_answer_comes_back_in_the_requested_language(manual):
    de = manual.search("What does E-204 mean?", "de")
    assert de["language"] == "de" and de["sections"][0]["source"] == "handbook.de.md#E-204"
    assert "Spindel" in de["sections"][0]["text"]
    en = manual.search("Was bedeutet E-204?", "en")
    assert en["sections"][0]["title"] == "Spindle temperature too high"


def test_language_guess_without_hint(manual):
    assert manual.search("Wie sperre ich die Maschine ab?")["language"] == "de"
    assert manual.search("How do I lock out the machine?")["language"] == "en"
    assert guess_language("Schutztür öffnen") == "de"


def test_no_match(manual):
    r = manual.search("What is the weather tomorrow?")
    assert r["found"] is False and "no section" in r["note"]
    r = manual.search("What does E-999 mean?")
    assert r["found"] is False and "E-999" in r["note"]


def test_bad_input(manual):
    assert "error" in manual.search("")
    assert "error" in manual.search(" ")


def test_tokenize_drops_stopwords_and_folds_endings():
    assert tokenize("Wie wechsle ich die Filter?") == tokenize("wechsle Filtern")
    assert "e-204" in tokenize("Alarm E 204")


def test_ask_knowledge_through_dispatch():
    shop = ShopFloor()
    r = shop.call("ask_knowledge", {"question": "Was bedeutet W-118?", "language": "de"})
    assert r["found"] and r["sections"][0]["source"] == "handbook.de.md#W-118"
    assert "error" in shop.call("ask_knowledge", {"question": "x", "language": "fr"})
    assert "error" in shop.call("ask_knowledge", {"question": 42})
    assert "error" in shop.call("ask_knowledge", {})


# --- document formats --------------------------------------------------------
def test_markdown_sections_ids_and_keywords():
    md = "# Doc title\n\nIntro that is not a section.\n\n## [X-1] First\nBody one.\nKeywords: a, b\n\n## Second part\nBody two.\n"
    s = parse_markdown(md, "fallback")
    assert [(x.id, x.title, x.text, x.keywords) for x in s] == [
        ("X-1", "First", "Body one.", "a, b"), ("second-part", "Second part", "Body two.", "")]


def test_markdown_without_headings_is_one_section():
    s = parse_markdown("Just a paragraph of rules.", "House rules")
    assert [(x.id, x.title) for x in s] == [("house-rules", "House rules")]


def test_text_titles_are_lines_on_their_own_or_ending_in_a_colon():
    txt = ("Cleaning SOP\n\nApplies to all lines and all shifts.\n\nDaily cleaning:\nFoam, wait 15 minutes,\nthen rinse "
           "from top to bottom\nwith cold water.\n\nWeekly checks\n\nCheck the drains.")
    s = parse_text(txt, "fallback")
    assert [x.title for x in s] == ["Cleaning SOP", "Daily cleaning", "Weekly checks"]
    assert s[1].text == "Foam, wait 15 minutes, then rinse from top to bottom with cold water."


def test_all_three_formats_of_the_food_plant_are_indexed(food):
    assert food.documents == {
        "alarms.de.md": 6, "alarms.en.md": 6, "allergen_umstellung.txt": 4,
        "hygiene.de.md": 4, "hygiene.en.md": 4, "product_sheets.pdf": 2,
    }


@pytest.mark.parametrize("question,lang,source", [
    ("Was bedeutet E 710?", "de", "alarms.de.md#E-710"),
    ("How do I change the slicer blade?", "en", "alarms.en.md#BLADE"),
    ("Glass broke near line 1, what now?", "en", "hygiene.en.md#HYG-GLASS"),
    ("Wen rufe ich bei einem Unfall?", "de", "hygiene.de.md#ESCALATION"),
    ("Wie reinige ich bei einem Allergenwechsel?", "de", "allergen_umstellung.txt#allergen-reinigung-bei-produktwechsel"),
    ("What is the sealing temperature for the potato salad?", "en", "product_sheets.pdf#page-2"),
])
def test_food_plant_answers_cite_document_and_section(food, question, lang, source):
    r = food.search(question, lang)
    assert r["found"] and r["sections"][0]["source"] == source


def test_single_language_document_is_returned_in_its_own_language(food):
    r = food.search("What do I do with an allergen changeover?", "en")
    hit = r["sections"][0]
    assert hit["source"].startswith("allergen_umstellung.txt#") and hit["text_language"] == "de"
    pdf = food.search("Welche Allergene sind im Kartoffelsalat?", "de")["sections"][0]
    assert pdf["source"] == "product_sheets.pdf#page-2" and pdf["text_language"] == "en"
    assert "egg, mustard" in pdf["text"]


def test_long_sections_are_cut_for_the_llm(tmp_path):
    (tmp_path / "long.en.md").write_text("## Long rule\n" + "Wear gloves at all times. " * 100, encoding="utf-8")
    hit = KnowledgeBase(tmp_path).search("gloves", "en")["sections"][0]
    assert len(hit["text"]) <= 905 and hit["text"].endswith("…")


def test_food_plant_has_no_metal_plant_knowledge(food):
    assert food.search("Was bedeutet E-204?", "de")["found"] is False


@pytest.mark.parametrize("text,expected", [
    ("What do I have to do before I open a machine?", True),
    ("How do I reset the emergency stop?", True),
    ("Was bedeutet der Alarm E204?", True),
    ("Wie setze ich den Not-Aus zurück?", True),
    ("Wen rufe ich bei einer Verletzung an?", True),
    ("What is the status of line 4?", False),
    ("Wie ist der Status von Linie 2?", False),
    ("Create a maintenance ticket for machine 7.", False),
    ("Welche Alarme sind gerade auf Linie 3 aktiv?", False),
])
def test_knowledge_intent(text, expected):
    assert knowledge_intent(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("Is it safe to open the oven while it runs?", True),
    ("What should I do if a chemical gets in my eyes?", True),
    ("Darf ich ohne Schutzbrille an die Presse?", True),
    ("Wie verhalte ich mich bei einem Brand?", True),
    # STT misspelling from the Day 12 eval (de_23): matched by prefix
    ("Welche Schutzausrostung brauche ich an der Schweißlinie?", True),
    ("Someone cut their hand, what now?", False),  # no safety word: the LLM + documents decide
    ("What is torque, actually?", False),
    ("Was ist der Unterschied zwischen OEE und Verfügbarkeit?", False),
    ("Wie ist der Status von Linie 2?", False),
])
def test_safety_intent(text, expected):
    assert safety_intent(text) is expected

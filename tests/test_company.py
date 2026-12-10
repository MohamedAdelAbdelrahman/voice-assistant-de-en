"""Company profiles: config loading, per-company tools and prompt, general chat and the safety rule."""
from __future__ import annotations

import pytest

from functions.adapters import JsonAdapter, ShopFloorAdapter, make_adapter
from functions.company import ALL_TOOLS, CompanyError, list_companies, load_company
from functions.tools import ShopFloor
from pipeline.llm import NO_SAFETY_ANSWER, build_system_prompt
from tests.test_llm_ollama import FakeOllama, chunks
from pipeline.llm_ollama import OllamaAssistant


@pytest.fixture(scope="module")
def metall():
    return load_company("muster_metall")


@pytest.fixture(scope="module")
def feinkost():
    return load_company("muster_feinkost")


def assistant(company, script):
    client = FakeOllama(script)
    return OllamaAssistant(ShopFloor.for_company(company), client=client), client


# --- config ----------------------------------------------------------------
def test_both_example_companies_load(metall, feinkost):
    assert list_companies() == ["muster_feinkost", "muster_metall"]
    assert (metall.name, metall.assistant_name, metall.tools) == ("Muster Metallbau GmbH", "Max", ALL_TOOLS)
    assert feinkost.assistant_name == "Lena" and "get_machine_telemetry" not in feinkost.tools
    assert feinkost.docs_dir.is_dir() and feinkost.contact["de"]


def test_stt_vocabulary_becomes_the_whisper_prompt(metall, feinkost):
    from pipeline.stt import DEFAULT_PROMPTS

    assert metall.stt_prompts() == DEFAULT_PROMPTS  # Day 8 numbers were measured with these
    assert "Metalldetektor" in feinkost.stt_prompts()["de"] and feinkost.stt_prompts()["en"].endswith(".")


def test_company_from_env(monkeypatch):
    monkeypatch.setenv("COMPANY", "muster_feinkost")
    assert load_company().key == "muster_feinkost"


def write(tmp_path, text, docs=True):
    if docs:
        (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "company.yaml").write_text(text, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("yaml_text,message", [
    ("assistant_name: A\n", "'name' is required"),
    ("name: X\nassistant_name: A\ntools: [get_line_status, order_parts]\n", "unknown tool"),
    ("name: X\nassistant_name: A\nlanguages: [fr]\n", "languages"),
    ("name: X\nassistant_name: A\ndocuments: missing\n", "document folder"),
    ("name: X\nassistant_name: A\nvocabulary: {de: Linie 3}\ndocuments: docs\n", "list of strings"),
])
def test_bad_configs_are_rejected_with_a_clear_message(tmp_path, yaml_text, message):
    with pytest.raises(CompanyError, match=message):
        load_company(write(tmp_path, yaml_text))


def test_unknown_company_lists_the_known_ones():
    with pytest.raises(CompanyError, match="muster_feinkost"):
        load_company("does_not_exist")


# --- data adapter ----------------------------------------------------------
def test_json_adapter_implements_the_interface(feinkost):
    adapter = make_adapter(feinkost)
    assert isinstance(adapter, JsonAdapter) and isinstance(adapter, ShopFloorAdapter)
    assert len(adapter.lines()) == 3 and len(adapter.machines()) == 8


def test_custom_adapter_plugs_into_the_tools(metall):
    class FakeMes:
        """What a plant's MES adapter looks like to the tools."""
        def __init__(self):
            self.stored = []
        def lines(self): return [{"id": 7, "name": "Line 7", "status": "running", "output_per_hour": 10,
                                  "target_per_hour": 10, "oee": 0.9, "machines": [70]}]
        def machines(self): return [{"id": 70, "name": "Robot", "line_id": 7, "status": "running"}]
        def alarms(self): return []
        def tickets(self): return self.stored
        def add_ticket(self, t): self.stored.append(t); return t
        def machine_telemetry(self, m): return {"machine_id": m["id"], "note": "from OPC UA"}

    mes = FakeMes()
    shop = ShopFloor(company=metall, adapter=mes)
    assert shop.call("get_line_status", {"line_id": 7})["machines"][0]["name"] == "Robot"
    assert "error" in shop.call("get_line_status", {"line_id": 1})
    assert shop.call("create_ticket", {"machine_id": 70, "description": "gripper slips"})["created"]
    assert mes.stored[0]["id"] == "T-0001"
    schema = next(s for s in shop.schemas if s["name"] == "get_line_status")
    assert schema["parameters"]["properties"]["line_id"]["minimum"] == 7


# --- per-company tools and prompt -----------------------------------------
def test_disabled_tool_is_gone_from_schemas_dispatch_and_prompt(feinkost):
    shop = ShopFloor.for_company(feinkost)
    assert "get_machine_telemetry" not in {s["name"] for s in shop.schemas}
    assert "unknown tool" in shop.call("get_machine_telemetry", {"machine_id": 1})["error"]
    prompt = build_system_prompt(shop)
    assert "get_machine_telemetry" not in prompt and "ask_knowledge" in prompt


def test_schemas_use_the_plants_numbers(feinkost):
    shop = ShopFloor.for_company(feinkost)
    line = next(s for s in shop.schemas if s["name"] == "get_line_status")["parameters"]["properties"]["line_id"]
    assert (line["minimum"], line["maximum"]) == (1, 3)
    assert "error" in shop.call("create_ticket", {"machine_id": 9, "description": "broken"})


def test_prompt_names_the_company_and_its_numbers(metall, feinkost):
    p1 = build_system_prompt(ShopFloor.for_company(metall))
    p2 = build_system_prompt(ShopFloor.for_company(feinkost))
    assert "You are Max" in p1 and "Muster Metallbau GmbH" in p1 and "Lines are numbered 1 to 5 and machines 1 to 12" in p1
    assert "You are Lena" in p2 and "food packaging" in p2 and "Lines are numbered 1 to 3 and machines 1 to 8" in p2
    assert "quality assurance" in p2  # contact for questions the documents don't answer


def test_prompt_allows_marked_general_answers_but_not_for_safety(metall):
    p = build_system_prompt(ShopFloor.for_company(metall))
    assert '"Generally speaking,"' in p and '"Allgemein gesagt,"' in p
    assert "Never do this for safety" in p


# --- routes: tool, document, general, safety refusal -----------------------
def test_general_question_is_answered_without_tools_and_marked_general(metall):
    a, client = assistant(metall, [chunks("Generally speaking, torque is a turning force.")])
    r = a.respond("What is torque, actually?", "en")
    assert r.route == "general" and r.tool_calls == [] and r.text.startswith("Generally speaking")
    assert len(client.requests) == 1


def test_document_and_tool_routes(metall):
    a, _ = assistant(metall, [chunks("Laut Abschnitt LOTO: absperren.")])
    assert a.respond("Was muss ich tun, bevor ich die Maschine öffne?", "de").route == "document"
    a, _ = assistant(metall, [chunks(tool_calls=[("get_line_status", {"line_id": 2})]), chunks("Linie 2 läuft langsam.")])
    assert a.respond("Wie läuft Linie 2?", "de").route == "tool"


@pytest.mark.parametrize("question,lang", [
    ("Is it safe to touch a forklift battery?", "en"),
    ("Wie verhalte ich mich bei einem Brand in der Halle?", "de"),
])
def test_safety_question_without_document_answer_never_reaches_the_llm(feinkost, question, lang):
    a, client = assistant(feinkost, [])  # any LLM request would fail: the script is empty
    text = "".join(a.stream(question, lang))
    assert a.last.route == "safety_refusal" and client.requests == []
    assert text == NO_SAFETY_ANSWER[lang].format(contact=feinkost.contact[lang])
    assert [c.name for c in a.last.tool_calls] == ["ask_knowledge"]  # it did look first
    assert a.history[-1] == {"role": "assistant", "content": text}


def test_safety_question_the_documents_cover_goes_to_the_llm_with_the_section(feinkost):
    a, client = assistant(feinkost, [chunks("Laut HYG-GLASS: Linie sofort stoppen.")])
    r = a.respond("Was ist die Sicherheitsregel bei Glasbruch?", "de")
    assert r.route == "document" and len(client.requests) == 1
    assert "hygiene.de.md#HYG-GLASS" in client.requests[0]["messages"][-2]["content"]


def test_safety_question_in_a_company_without_documents_is_refused(tmp_path):
    root = write(tmp_path, "name: X\nassistant_name: A\ntools: [get_line_status]\n"
                           "data: {adapter: json, shopfloor: ../shop.json}\n", docs=False)
    import json
    from functions.company import default_company
    (tmp_path.parent / "shop.json").write_text(json.dumps(make_adapter(default_company()).data), encoding="utf-8")
    company = load_company(root)
    a, client = assistant(company, [])
    assert "".join(a.stream("Is it safe to open the press?", "en")).startswith("I can't find this")
    assert a.last.route == "safety_refusal" and a.last.tool_calls == [] and client.requests == []

"""The eval dataset must stay consistent with the tools it scores against."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from functions.tools import TOOL_SCHEMAS, ShopFloor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_eval_dataset import build  # noqa: E402

ROWS = [json.loads(line) for line in (ROOT / "eval" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
SCHEMAS = {s["name"]: s["parameters"] for s in TOOL_SCHEMAS}


def test_file_is_up_to_date_with_the_generator():
    assert ROWS == build(), "run scripts/make_eval_dataset.py"


def test_size_and_split():
    assert len(ROWS) == 60 and len({r["id"] for r in ROWS}) == 60
    for lang in ("de", "en"):
        rows = [r for r in ROWS if r["lang"] == lang]
        assert Counter(r["route"] for r in rows) == {"tool": 24, "interpreter": 3, "general": 2, "out_of_scope": 1}
        tools = Counter(r["function"] for r in rows if r["route"] == "tool")
        assert set(tools) == set(SCHEMAS) and min(tools.values()) >= 4


@pytest.mark.parametrize("row", [r for r in ROWS if r["route"] == "tool"], ids=lambda r: r["id"])
def test_expected_call_is_valid(row):
    props = SCHEMAS[row["function"]]["properties"]
    assert set(row["args"]) | set(row["free_args"]) <= set(props)
    args = dict(row["args"])
    for k in row["free_args"]:
        args[k] = row["text"]  # stand-in for the free text the LLM writes
    out = ShopFloor().call(row["function"], args)
    assert "error" not in out, out


@pytest.mark.parametrize("row", [r for r in ROWS if r["function"] == "ask_manual"], ids=lambda r: r["id"])
def test_handbook_items_retrieve_their_section_first(row):
    out = ShopFloor().call("ask_manual", {"question": row["text"], "language": row["lang"]})
    assert out["sections"][0]["source"].endswith("#" + row["section"])


def test_interpreter_items_have_a_reference_in_the_other_language():
    for r in ROWS:
        assert ("reference" in r) == (r["route"] == "interpreter")
        assert (r["mode"] == "interpreter") == (r["route"] == "interpreter")


def test_audio_paths():
    for r in ROWS:
        assert r["audio"] == f"eval/audio/{r['lang']}/{r['id'].split('_')[1]}.wav"

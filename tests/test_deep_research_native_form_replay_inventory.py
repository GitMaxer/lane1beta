from types import SimpleNamespace
import pytest
from tools.probes.deep_research.native_form_replay_inventory import make_replay_inventory,verify_replay_visits

def encode(s):return list(s.encode("utf-8"))
def facts():
    return [SimpleNamespace(key=(str(n),"chemical-symbol","IUPAC"),prompt=f"What is the chemical symbol for element {n}?",answer=" "+a) for n,a in [(14,"Si"),(22,"Ti")]]

def test_same_source_and_answer_budget_but_distinct_training_forms():
    plans,manifest=make_replay_inventory(facts(),encode,["Atomic number 14: what is its chemical symbol?"])
    assert len(plans["canonical"])==len(plans["diverse"])==4
    a,b=manifest["canonical"],manifest["diverse"]
    assert [r["answer_ids"] for wave in a for r in wave]==[r["answer_ids"] for wave in b for r in wave]
    assert len({wave[0]["pair_id"] for wave in a})==1
    assert len({wave[0]["pair_id"] for wave in b})==3
    r=[dict(pair_receipts=[dict(pair_id=item["pair_id"]) for item in wave]) for wave in b]
    assert verify_replay_visits(b,r)["pairs"]==8
    with pytest.raises(ValueError,match="ordered replay"):
        verify_replay_visits(a,r)

def test_fail_closed_encoded_overlap_and_duplicate_identity():
    with pytest.raises(ValueError,match="overlap"):
        make_replay_inventory(facts(),encode,["For element 14, provide the chemical symbol."])
    with pytest.raises(ValueError,match="duplicate source"):
        make_replay_inventory([facts()[0],facts()[0]],encode,[])

from dataclasses import replace
import pytest
from tools.probes.deep_research.native_event_admission import (
    EventReceipt, choose_idle_dose, DOSES)
from ziwago.organism.trainer_handoff import data_sha256

def probe_factory(valid):
    visited=[]
    def probe(dose,prompts):
        visited.append(dose)
        return [EventReceipt(data_sha256(p),dose in valid,3,"a"*64) for p in prompts]
    return probe,visited

@pytest.mark.parametrize("valid,expected,visited",[
    ({0,3},0,[0]),({3,12},3,[0,3]),({6},6,[0,3,6]),(set(),None,list(DOSES))])
def test_first_complete_coverage_or_abstain(valid,expected,visited):
    p,actual=probe_factory(valid)
    dose,attempts=choose_idle_dose(["a","b"],p)
    assert dose==expected and actual==visited and [d for d,_ in attempts]==visited

@pytest.mark.parametrize("change",[
    {"eventful":1},{"physical_ticks":0},{"receipt_sha256":"fake"},{"prompt_sha256":"wrong"}])
def test_invalid_receipts_rejected(change):
    def probe(dose,prompts):
        return [replace(EventReceipt(data_sha256(p),True,3,"a"*64),**change) for p in prompts]
    with pytest.raises(ValueError,match="invalid physical"):
        choose_idle_dose(["a","b"],probe)

def test_partial_is_not_admitted():
    def probe(dose,prompts):
        return [EventReceipt(data_sha256(p),i==0,3,"a"*64) for i,p in enumerate(prompts)]
    assert choose_idle_dose(["a","b"],probe)[0] is None

def test_duplicate_prompts_refused():
    with pytest.raises(ValueError,match="unique"):
        choose_idle_dose(["a","a"],lambda *_: [])

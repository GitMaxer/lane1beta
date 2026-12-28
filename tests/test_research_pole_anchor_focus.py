import torch
from types import SimpleNamespace
import pytest
from ziwago.research.pole_anchor_focus import observe_pole_focus
from tools.probes.deep_research_v_pole_anchor_focus import linked

def fixture(count=1):
    vocab={0:" the",1:" red",2:" cup",3:" near",4:" blue",5:" book",6:".",7:" what",8:" color",9:"?"}
    ids=[0,1,2,3,4,5,6,7,8,2,9];g=torch.Generator().manual_seed(7)
    vecs={i:torch.randn(64,generator=g) for i in vocab}
    poles=[torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0) for _ in range(count)]
    core=SimpleNamespace(encode_text=lambda _:ids,decode_token=vocab.get,get_vec64=vecs.get,
                 last_selected_ca3_pole_indices=[7]*count,_evaluation_depth=1,compute_clause_attractor_poles=lambda *_:poles)
    return core,poles

def test_pole_focus_only_exact_prompt_and_restore():
    c,p=fixture();native=c.compute_clause_attractor_poles
    with observe_pole_focus(c,"prompt","focus") as rr:
        assert c.compute_clause_attractor_poles("other") is p
        r=c.compute_clause_attractor_poles("prompt")
        assert not torch.equal(r[0],p[0]) and rr[0]["actual_selected_ca3_ids"]==[7]
        linked(rr,[{"q_sha256":rr[0]["sent_pole_sha256"]}])
        with pytest.raises(RuntimeError,match="did not reach"):linked(rr,[{"q_sha256":"0"*64}])
    assert c.compute_clause_attractor_poles is native

def test_multiple_poles_abstain_without_rewriting():
    c,p=fixture(2)
    with observe_pole_focus(c,"prompt","focus") as rr:
        assert c.compute_clause_attractor_poles("prompt") is p
        assert rr[0]["status"]=="abstain_multiple_or_missing_poles"

"""Public TDR gate contract before any physical/decoder work.

No Flat/organism is instantiated. Run the exact native orchestration methods
on a lightweight boundary fixture with an injected proposal and intercept the
call to the physical component. We do not test language quality here.
"""
from types import SimpleNamespace
import pytest
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


class CapturedBoundary(RuntimeError):pass


class Loop:
    token_ids=[10,20,30,40,50]


class Probe:
    _language_tdr_context_scores=Flat._language_tdr_context_scores
    _language_token_distribution=Flat._language_token_distribution
    def __init__(self):
        self.dendritic_plateau_readout=SimpleNamespace(
            col_to_tok=[10,20,30],tok_to_col={10:0,20:1,30:2})
        self.spiking_language_loop=Loop()
        self.ba44_syntax_enabled=False
        self.tdr_enabled=True
        self.tdr_candidate_budget=8;self.tdr_pool_a=4;self.tdr_pool_b=4
        self.tdr_pool_c=3;self.tdr_pool_c_enabled=True
        self.neuromodulation_enabled=False
        self.calls=[]
        self.received=None
        self._last_tdr_report={"selected_tokens":[10],"stale":True}
    def _episodic_language_votes(self,q,prefix):
        return {10:.25},"test-only"
    def _tdr_index(self):
        return self
    def propose(self,q,prefix,ids,**kw):
        self.calls.append(kw)
        return SimpleNamespace(report={"selected_tokens":[20],"context_scores":{20:.5}})
    def _language_token_components(self,*args,**kwargs):
        self.received=kwargs
        raise CapturedBoundary("stop before all physical computation")


def call(p,**kwargs):
    with pytest.raises(CapturedBoundary):
        p._language_token_distribution(torch.ones(64)/8,[],0,**kwargs)
    return p.received


def test_explicit_tdr_off_clears_stale_context_and_does_not_whitelist_decoder():
    a=Probe()
    on=call(a,use_tdr=True)
    assert len(a.calls)==1
    assert a._last_tdr_report["role"]=="mesh_context_address"
    assert a._last_tdr_report["decoder_whitelist"] is False
    assert on["tdr_context_scores"]=={20:.5}
    assert on["candidate_cols"]==[1]
    assert on["output_token_ids"]==[10,20,30,40,50]
    off=call(a,use_tdr=False)
    assert len(a.calls)==1 # no new TDR query
    assert a._last_tdr_report is None
    assert off["tdr_context_scores"]=={}
    assert off["candidate_cols"] is None
    assert off["output_token_ids"]==on["output_token_ids"]
    assert off["episodic_votes"]==on["episodic_votes"]
    assert off["use_tdr_context"] is on["use_tdr_context"] is False
    # Inference's explicit disable is scoped, not a persistent mutation.
    again=call(a,use_tdr=True)
    assert len(a.calls)==2
    assert again["candidate_cols"]==on["candidate_cols"] and again["tdr_context_scores"]==on["tdr_context_scores"]


def test_pool_c_ablation_is_distinct_from_explicit_tdr_omission():
    a=Probe()
    selected=call(a,use_tdr=True,ablation={"hippo_pool":True})
    assert len(a.calls)==1
    assert a.calls[0]["pool_c"]==0 and a.calls[0]["pool_c_scores"]=={}
    assert selected["episodic_votes"]=={}
    assert selected["tdr_context_scores"]=={20:.5}
    assert selected["candidate_cols"]==[1]
    assert selected["output_token_ids"]==[10,20,30,40,50]

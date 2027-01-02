from types import SimpleNamespace
import torch
from .diagnostic import retrieval_terms,RETRIEVAL_MIN,RECRUIT_MERGE
from ziwago.cognition.language.parts.readout_math import ReadoutMath


def fixture():
    return SimpleNamespace(w_ca3_attractors=torch.tensor([[1.,0.],[0.,1.]]),w_ca3_sdr=torch.tensor([[1.,0.],[0.,1.]]),sdr_column_usage=torch.ones(2),w_ca3_salience=torch.ones(2))


def test_shadow_matches_actual_stock_terms_with_recent_habituation():
    r=fixture();q=torch.tensor([.8,.6]);sdr=torch.tensor([0.,1.]);recent=[torch.tensor([1.,0.])]
    t=retrieval_terms(r,q,sdr,recent);out,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(r,q,sdr,recent_poles=recent)
    assert t['winner']==r.last_top_pole_idx==1 and torch.equal(out,r.w_ca3_attractors[1]);assert [p[0]for p in poles]==t['top_scores'];assert t['habituation'][0]<1


def test_empty_and_no_positive_stock_admission():
    r=fixture();q=torch.tensor([-1.,0.]);t=retrieval_terms(r,q,None,None);out,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(r,q)
    assert t['winner']is None and not poles and torch.equal(out,q)
    r.w_ca3_attractors=r.w_ca3_attractors[:0];t=retrieval_terms(r,q,None,None);out,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(r,q)
    assert t['winner']is None and not poles and torch.equal(out,q)
    assert RETRIEVAL_MIN==.12 and RECRUIT_MERGE==.985

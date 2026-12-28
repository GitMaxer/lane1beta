"""Conservative residual bounds, ties, stale inputs and actual native read parity."""
import torch
import pytest

from ziwago.research.cam_certified_anchor import CertifiedAnchorIndex,_cos
from ziwago.research.cam_sensory_anchor import SensoryPolicy,select_ranked,sensory_read_trial
from tools.probes.cam_native_phase33 import build,query_owner,queries


@pytest.mark.parametrize("width",[16,64,128])
def test_certified_decision_matches_exact_scan_and_upper_bounds(width):
    gen=torch.Generator().manual_seed(width)
    anchors={i:torch.randn(width,generator=gen) for i in range(24)}
    for fraction in (.5,.75):
        index=CertifiedAnchorIndex(anchors,fraction=fraction)
        for q in [anchors[i]+.5*torch.randn(width,generator=gen) for i in range(4)]+[torch.randn(width,generator=gen) for _ in range(4)]:
            rank=sorted([(i,_cos(q,v)) for i,v in anchors.items()],key=lambda p:(-p[1],p[0]))
            for threshold,margin in ((.75,.2),(.3,.1),(.85,0.),(0.,0.)):
                p=SensoryPolicy("raw_scan_only",threshold,margin)
                result,receipt=index.search(q,threshold=threshold,margin=margin)
                assert result==select_ranked(rank,p) and not receipt["bound_violation"]
                bounds=dict(receipt["upper_bounds"])
                assert all(bounds[i]>=v for i,v in rank)
                assert receipt["exact_evaluations"]<=len(anchors)


def test_ties_boundaries_and_stale_anchor_fail_closed():
    x=torch.tensor([1.,0.,0.,0.]);y=x.clone();z=torch.tensor([0.,1.,0.,0.])
    index=CertifiedAnchorIndex({0:x,1:y,2:z},fraction=.5)
    result,r=index.search(x,threshold=1.,margin=0.)
    assert result is None and not r["bound_violation"]
    x.add_(.1)
    with pytest.raises(RuntimeError,match="changed"):index.search(y,threshold=.75,margin=.2)


def test_actual_native_certified_read_exact_and_prunes():
    h,x,bank,writes=build(257,16);q=queries(x,257,.5)
    a=query_owner(h,q,SensoryPolicy("raw_scan_only",.75,.2))
    b=query_owner(h,q,SensoryPolicy("certified_raw",.75,.2,projection_fraction=.75))
    assert [(r["chosen_eid"],r["actual_ca3_sha256"],r["actual_mismatch"]) for r in a]==[
        (r["chosen_eid"],r["actual_ca3_sha256"],r["actual_mismatch"]) for r in b]
    assert sum(r["certificate"]["exact_evaluations"] for r in b)<len(q)*16
    assert all(r["dht"] is None for r in b)


def test_actual_stale_index_scope_abstains():
    h,x,_,writes=build(257,16);eid=writes[0]["eid"]
    with sensory_read_trial(h,SensoryPolicy("certified_raw",.75,.2),disposable=True) as rows:
        h.cam_sensory_anchors[eid]["input"].add_(.01)  # deliberate disposable negative control
        h.step(torch.from_numpy(x[0]),ach=.8,adenosine=0.,learn=False)
    assert rows[-1]["source"]=="centered_cue" and rows[-1]["chosen_eid"] is None
    assert rows[-1]["certificate"]["reason"]=="stale_index_abstention"

import torch
from tools.probes.deep_research.native_feature_drift_transport import drift_transport_audit

def test_transport_uses_leave_prompt_out_and_no_output_targets():
    a=torch.tensor([[1.,0.],[1.,.1],[1.,.2],[1.,.3]])
    b=a*.5
    r=drift_transport_audit(a,b,["x","x","y","y"],ridge=.01)
    assert r["ridge_transport"]["mean_l2"]<r["baseline"]["mean_l2"]
    assert sum(x["count"] for x in r["folds"])==4 and not r["actual_native_counterfactual"]

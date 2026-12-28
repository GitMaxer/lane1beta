import torch
import pytest
from ziwago.research.cam_source_pair_credit import proposal,SourcePairPolicy,MODES

def test_pair_credit_norm_and_exact_terminal_nullspace():
    torch.manual_seed(21)
    W=torch.randn(8,5)*.1
    x=torch.randn(4,8);y=torch.tensor([1,2,2,1])
    terminal=torch.randn(2,8)
    results={}
    for mode in MODES:
        candidate,r=proposal(W,x,y,terminal,0,SourcePairPolicy(mode))
        assert abs(r["actual_norm"]-2)<1e-5
        assert torch.allclose(terminal@candidate,terminal@W,atol=1e-5,rtol=0.)
        results[mode]=candidate
    assert not torch.equal(results["source_pair"],results["shuffled_pair"])
    with pytest.raises(ValueError):proposal(W,x,torch.tensor([1,1,2,1]),terminal,0,SourcePairPolicy("source_pair"))
    with pytest.raises(ValueError):proposal(W,x,y,terminal,1,SourcePairPolicy("source_pair"))
    with pytest.raises(ValueError):proposal(W,x,y,torch.eye(8),0,SourcePairPolicy("source_pair"))
    # Actual source-bound archived rows, including a failed admission. No
    # native rollout re-execution and no candidate selection from heldout.
    import gzip,json
    from pathlib import Path
    from tools.probes.cam_source_pair_credit_audit import audit
    path=Path(__file__).resolve().parents[1]/"docs/archive/cam_phase93_source_credit_fresh_2026-12-28.json.gz"
    with gzip.open(path,"rt",encoding="utf-8") as f:raw=json.load(f)
    result=audit(raw)
    assert result["admission_by_seed"]=={1009:"no_complete_native_source_bound_pair",1013:"admitted",1019:"admitted"}
    assert result["bounds_by_seed"][1013]["radius2_impossible"]
    assert not result["bounds_by_seed"][1019]["radius2_impossible"]
    assert result["metrics"]["source_pair/held"]["both_correct_content_pair_signs"]==3
    assert result["metrics"]["source_pair/held"]["both_correct"]==0
    assert result["metrics"]["shuffled_pair/held"]["both_correct_content_pair_signs"]==0
    raw["fixtures"][1]["selected"][0][0]=2
    with pytest.raises(AssertionError):audit(raw)

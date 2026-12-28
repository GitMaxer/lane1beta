import torch
import pytest
from tools.probes.deep_research.native_balanced_margin import feature_geometry,balanced_margin_sphere_fit

def test_contradictory_identical_physical_rows_prove_impossible_margin():
    w=torch.eye(3);x=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    r=feature_geometry(w,x,(0,1),(0,1,2),1)
    assert r["exact_conflicting_pairs"]==1 and r["strongest_pair_upper_bound"]==0
    assert r["impossible_stop_content_pairs"]==1 and r["necessary_only"]

def test_full_fixed_competitor_margin_and_scope_preservation():
    w=torch.tensor([[-.8,-.6,1.],[.6,-.8,0.],[0.,0.,0.]])
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
    fitted,active,r=balanced_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,max_iter=16)
    assert active==(0,1) and torch.equal(fitted[:,2],w[:,2])
    torch.testing.assert_close(fitted.norm(dim=0),w.norm(dim=0))
    assert r["loss_after"]<=r["loss_before"] and r["unsupported_columns_preserved"]==1
    # Fixed high scorer on first row makes positive required margin impossible.
    assert feature_geometry(w,x,(0,1),(0,1,2),1)["impossible_fixed_competitor_rows"]>=1
    assert not r["execution_permitted"]

def test_separated_content_and_stop_can_jointly_win():
    w=torch.tensor([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
    fitted,_,r=balanced_margin_sphere_fit(w,x,(0,1),(0,1,2),eos=1,max_iter=60)
    assert r["content"]["margin_satisfied"]==1 and r["stop"]["margin_satisfied"]==1
    assert (x@fitted).argmax(1).tolist()==[0,1]

def test_invalid_schema_or_no_stop_refused():
    w=torch.eye(3);x=torch.eye(3)[:2]
    for labels,ids,eos in [((0,0),(0,1,2),1),((0,1),(0,1,1),1),((0,5),(0,1,2),1)]:
        with pytest.raises(ValueError):balanced_margin_sphere_fit(w,x,labels,ids,eos=eos)


def test_exact_class_collision_gives_deterministic_raw_accuracy_ceiling():
    from tools.probes.deep_research.native_balanced_margin import exact_collision_ceiling
    x=torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    r=exact_collision_ceiling(x,(2,3,2,4,4))
    assert r["exact_feature_groups"]==2 and r["conflicting_groups"]==1
    assert r["deterministic_raw_correct_upper_bound"]==4 and r["conflicts"][0]["unavoidable_row_errors"]==1
    assert r["observed_training_only"] and not r["release_permitted"]

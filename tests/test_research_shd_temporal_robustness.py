import json
import pytest
import torch
from tools.probes.deep_research_v_shd_temporal_robustness import permute,previous_inventory,BINS,DIM,SHIFT,train_readout

def test_temporal_controls_exact_multiset_and_mapping():
    x=torch.arange(BINS*DIM).reshape(BINS,DIM)
    assert torch.equal(permute(x,"shift")[SHIFT],x[0])
    assert torch.equal(permute(x,"reverse")[0],x[-1])
    for kind in ("clean","shift","reverse"):
        y=permute(x,kind)
        assert torch.equal(y.sort(0).values,x.sort(0).values)
    with pytest.raises(ValueError):permute(x,"invalid")

def test_prior_identity_and_overlap_guard(tmp_path):
    p=tmp_path/"a.json";q=tmp_path/"b.json"
    d={"asset_hashes":{"foo":1},"inventory":[{"split":"test","index":3}]}
    p.write_text(json.dumps(d));q.write_text(json.dumps(d))
    assert previous_inventory([p],{"foo":1})=={"train":set(),"test":{3}}
    with pytest.raises(ValueError):previous_inventory([p,q],{"foo":1})
    with pytest.raises(ValueError):previous_inventory([p],{"foo":2})

def test_readout_train_only_group_calibration():
    x=torch.eye(3).repeat(3,1);y=x.clone();shift=x.roll(1,1)
    for aug,n in ((False,9),(True,18)):
        _,cal=train_readout(x,shift,y,[1]*3+[2]*3+[3]*3,aug)
        assert len(cal["grid"])==10 and cal["selected"]["n"]==n

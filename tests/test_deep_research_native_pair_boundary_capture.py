from types import SimpleNamespace
import torch
from tools.probes.deep_research.native_pair_boundary_capture import observe_pair_boundaries,load_boundary

class Owner:
    def __init__(self):self.total_pairs_trained=2;self.W=torch.ones(2);self.calls=[]
    def compute_stimulus_vec64(self,ids):self.calls.append(tuple(ids));return self.W.clone()
    def export_runtime_state(self,**kwargs):return dict(pairs=self.total_pairs_trained,W=self.W.clone(),calls=tuple(self.calls))
def test_actual_pair_boundaries_not_duplicate_calls(tmp_path):
    o=Owner();pairs=[SimpleNamespace(stimulus_ids=[5]),SimpleNamespace(stimulus_ids=[7])]
    with observe_pair_boundaries(o,pairs,tmp_path,max_bytes=1000000) as rows:
        for p in pairs:
            o.total_pairs_trained+=1;o.compute_stimulus_vec64(p.stimulus_ids);o.compute_stimulus_vec64(p.stimulus_ids);o.W+=1
    assert [r["prefix"] for r in rows]==[0,1] and o.calls==[(5,),(5,),(7,),(7,)]
    assert torch.equal(load_boundary(rows[0])["W"],torch.ones(2))
    assert torch.equal(load_boundary(rows[1])["W"],torch.full((2,),2.))

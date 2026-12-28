import torch
from ziwago.research.cam_online_history_sketch import sketch_init,projected_feature,add_actual_direction,choose_sketch_victim
def test_factored_full_prefix_eviction():
    g=torch.Generator().manual_seed(7);s=sketch_init(33,9,7);rows=[]
    for i in range(10):
        p=projected_feature(torch.randn(33,generator=g),s);e=torch.randn(9,generator=g)
        add_actual_direction(s,p,e);rows.append(dict(sketch_feature=p,sketch_error=e,tick_ids=[i],retention_slot=[i,0]))
    candidates=rows[-5:];v,r=choose_sketch_victim(s,candidates,4)
    d=[]
    for i in range(5):
        S=sum((torch.outer(x["sketch_feature"],x["sketch_error"].double()) for j,x in enumerate(candidates) if i!=j),torch.zeros_like(s["total"]))
        d.append(float((S-.4*s["total"]).square().sum()))
    assert v==min(range(5),key=lambda j:(d[j],j))
    assert torch.allclose(torch.tensor(d,dtype=torch.float64),torch.tensor(r["union_costs"],dtype=torch.float64),rtol=0,atol=1e-10)

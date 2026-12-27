"""Deterministic CPU direct temporal/NSM and actual native Dual receipts."""
import json,random
import numpy as np
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.laplace import LaplaceBank
from ziwago.memory.dual_hippocampus import MergedLaplaceBank,DualHippocampus
from ziwago.memory.nsm import NarrativeSelfModule
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def digest(x):return data_sha256(export_runtime_tree(x))

def main():
    torch.set_num_threads(2);g=torch.Generator().manual_seed(7404);rows=[]
    for cls in (LaplaceBank,MergedLaplaceBank):
        b=cls(8)
        for dtype in (torch.float32,torch.float16,torch.bfloat16,torch.float64,torch.float32):
            for i in range(12):
                n=1 if i<6 else 3;x=torch.randn(n,8,generator=g).to(dtype)
                if i%4==0:x.zero_();x[0,0]=-0.
                b.step(x);r=[b.time_cells(),b.slow_profile()]
                if cls is MergedLaplaceBank:r.extend([b.context_summary(),b.estimate_elapsed_time(0)])
                rows.append(dict(owner=cls.__name__,dtype=str(dtype),i=i,state=digest(b),raw=data_sha256(r)))
    for autocast in (False,True):
        random.seed(7404);np.random.seed(7404);torch.manual_seed(7404)
        d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5)
        for i in range(24):
            x=torch.rand(1,32,generator=g)
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=autocast):
                out=d.tick(x,.8 if i%3 else .2,.1,learn=bool(i%2),token_event=bool(i%2))
            rows.append(dict(owner='dual',autocast=autocast,i=i,state=digest(d),raw=digest(out)))
    n=NarrativeSelfModule(8,7,seed=23)
    for i in range(24):
        x=torch.randn(8,generator=g);t=float(i if i%4 else max(0,i-3))
        n.record_episode(x,t,float(i%3)-1.,i%5*.25)
        if i%5==0:
            nr=NarrativeSelfModule(8,7,seed=67);nr.load_state_dict(n.export_state_dict());n=nr
        query_t=float(i-1);r=(n.retrieve(x,query_t),n.mood(query_t),n.self_vector(query_t),n.additive_prior(query_t))
        rows.append(dict(owner='nsm',i=i,state=digest(n),raw=data_sha256(r)))
    print(json.dumps(rows,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()

"""Deterministic owner-level CPU parity; run separately on pinned checkouts."""
import json,torch
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def run():
    g=torch.Generator().manual_seed(7403);rows=[]
    for dtype in (torch.float32,torch.float64):
        for batch in (1,3):
            v=VolumeTransmission(64,radius=16)
            for i in range(60):
                x=torch.rand(batch,64,dtype=dtype,generator=g)
                if i%4==0:x.zero_()
                if i%11==0:x[:,31]=1e-8
                sp=(torch.rand(batch,64,dtype=dtype,generator=g)>.5).to(dtype)
                if i%5==0:sp.zero_()
                dt=(.5,1.,2.,5.,10.,205.)[i%6]
                y=v.step(x,sp,dt)
                rows.append(dict(dtype=str(dtype),batch=batch,i=i,state=data_sha256(export_runtime_tree(v)),out=data_sha256(y)))
    return rows
if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))

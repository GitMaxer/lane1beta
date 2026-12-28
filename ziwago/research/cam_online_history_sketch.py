"""Experimental full-prefix gradient sketch retention from actual historic CE.

Keeps running sketch of every actual historic direction, not a full bank.
The finite random projection's objective is neither exact full gradient
geometry nor a guarantee about gradients under a later projector.
"""
import torch
from ziwago.organism.trainer_handoff import data_sha256

def sketch_init(d,vocab,seed,rank=16):
    if type(rank) is not int or not 1<=rank<=64 or not 1<=d<=8192 or not 1<=vocab<=65536:raise ValueError("Bounded native sketch geometry")
    g=torch.Generator().manual_seed(seed)
    bucket=torch.randint(rank,(d,),generator=g);sign=torch.randint(2,(d,),generator=g).double()*2.-1.
    return dict(bucket=bucket,sign=sign,total=torch.zeros(rank,vocab,dtype=torch.float64),n=0,rank=rank)
def projected_feature(x,s):
    if x.dtype!=torch.float32 or x.device.type!="cpu" or x.shape!=s["bucket"].shape or not bool(torch.isfinite(x).all()):raise ValueError("Actual finite native feature")
    p=torch.zeros(s["rank"],dtype=torch.float64);p.index_add_(0,s["bucket"],x.double()*s["sign"]);return p
def add_actual_direction(s,p,e):
    if p.dtype!=torch.float64 or e.dtype!=torch.float32 or p.shape!=(s["rank"],) or e.shape!=(s["total"].shape[1],) or not bool(torch.isfinite(e).all()):
        raise ValueError("Actual native local historical CE sketch")
    s["total"].add_(torch.outer(p,e.double()));s["n"]+=1
def choose_sketch_victim(s,candidates,budget):
    if not 1<=budget<=64 or len(candidates)!=budget+1 or s["n"]<len(candidates):raise ValueError("Bounded online historical union")
    P=torch.stack([r["sketch_feature"] for r in candidates])
    E=torch.stack([r["sketch_error"].double() for r in candidates])
    # Sum of candidates minus desired m/n-scaled cumulative actual sketch.
    D=P.T@E-(budget/s["n"])*s["total"]
    base=(D*D).sum()
    c=base-2.*((P@D)*E).sum(1)+P.square().sum(1)*E.square().sum(1)
    ticks=[r["tick_ids"][-1] for r in candidates];victim=min(range(len(c)),key=lambda i:(float(c[i]),ticks[i]))
    if float(c.min())<-1e-9:raise RuntimeError("Invalid weighted sketch objective")
    return victim,dict(candidate_slots=[r["retention_slot"] for r in candidates],candidate_ticks=ticks,full_prefix_count=s["n"],
        cumulative_sha256=data_sha256(s["total"]),union_costs=c.tolist(),victim_slot=candidates[victim]["retention_slot"],selected_cost=float(c[victim]),
        total_sketch_bytes=s["total"].numel()*8,projection_map_bytes=s["bucket"].numel()*8+s["sign"].numel()*8,retained_factor_bytes=budget*(P.shape[1]*8+E.shape[1]*4))

"""Cross the neural fields with teacher concepts before timing consolidation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_detail_fit import prepare
from voice_detail_consolidate import edge,evaluate,fit_once
from voice_detail_recovery import recover,diagnose
from rescore_population_credit import require


def match(rows):
    import torch
    from ziwago.cognition.language.detail_consolidation import match_fields
    return match_fields(torch.stack([r["memory"][1:] for r in rows]),
                        torch.tensor([[r["gold"][j] for j in (3,6)] for r in rows]))


def aligned(rows,order,pooling,request):
    import torch.nn.functional as F
    adjusted=[]
    for row in rows:
        measured=row["memory"]
        if pooling=="sum":
            p,m=recover(measured,request)
            measured=F.normalize(p*(m+m.sum()),dim=1)
        adjusted.append(dict(row,memory=measured[[0]+[1+j for j in order.tolist()]]))
    return adjusted


def run(d,n):
    import torch
    data,base,ledger,rows=prepare(d,n)
    order,scores=match(rows)
    edges=set(map(edge,rows))
    for group in edges:
        cv_order,_=match([r for r in rows if edge(r)!=group])
        require(torch.equal(order,cv_order),"Unstable field order")
    basis=dict(data["basis"],sites=data["basis"]["sites"][order])
    voice.record(stage="assignment",seed=n,contrasts=scores.tolist(),order=order.tolist(),folds=len(edges))
    for policy,pooling in (("aligned","mean"),("stable","sum")):
        current=aligned(rows,order,pooling,basis["request"])
        cv=evaluate(base,data["ids"],current,"joint")
        voice.record(stage="aligned",seed=n,policy=policy,cv=cv,similarity=diagnose(current))
        gate,w,stats=fit_once(base,data["ids"],current,"joint")
        out=dict(base,cfg=data["cfg"],architecture_id=data["architecture_id"],detail_basis=basis,
                 detail_gate=gate,W=w,statistics=stats,ids=data["ids"],experience=ledger.state_dict(),
                 detail_fit=policy,detail_pooling=pooling)
        with (d/f"{policy}{n}.pt").open("xb") as f:
            torch.save(out,f)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        run(Path(sys.argv[1]),n)

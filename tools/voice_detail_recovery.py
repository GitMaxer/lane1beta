"""Identify the common postsynaptic envelope on real teaching traces.

This inverse is solely for offline diagnosis on the fixed request. Real
rollouts use the measured activity itself and never invert a cue.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_detail_fit import prepare
from voice_detail_consolidate import evaluate,fit_once
from rescore_population_credit import require


def recover(memory,request):
    import torch
    import torch.nn.functional as F
    require(bool(request.abs().min()>0),"Unidentifiable carrier component")
    ratio=memory[0].double()/request.double()
    require(bool((ratio>0).all()),"Mismatched cue or nonpositive contact")
    mass=(2*ratio/ratio.mean()-1)/len(ratio)
    require(float(mass.min())>=-torch.finfo(memory.dtype).eps,"Mismatched postsynaptic envelope")
    encoded=F.normalize(memory.double()/ratio,dim=1)
    torch.testing.assert_close(encoded[0].float(),request)
    torch.testing.assert_close(F.normalize(encoded*(mass+mass.mean()),dim=1).float(),memory)
    return encoded.float(),mass.float()


def diagnose(rows):
    import torch
    x=torch.stack([r["memory"] for r in rows])
    labels=torch.tensor([[r["gold"][j] for j in (2,3,6)]for r in rows])
    stats=[]
    for i in range(3):
        sims=x[:,i]@x[:,i].T
        same=labels[:,i,None]==labels[None,:,i]
        match=same & ~torch.eye(len(x),dtype=torch.bool)
        other=~same
        stats.append(dict(within=float(sims[match].mean()),across=float(sims[other].mean()) if i else None,
                          nearest=int(same.gather(1,sims.fill_diagonal_(-torch.inf).argmax(1)[:,None]).sum())))
    return stats


def run(d,n):
    import torch
    import torch.nn.functional as F
    data,base,ledger,rows=prepare(d,n)
    for mode in ("original","shared","pooled"):
        adjusted=[]
        for r in rows:
            p,m=recover(r["memory"],data["basis"]["request"])
            v={"original":r["memory"],"shared":F.normalize(p*(m+m.sum()),dim=1),"pooled":p}[mode]
            adjusted.append(dict(r,memory=v))
        cv=evaluate(base,data["ids"],adjusted,"joint")
        voice.record(stage="geometry",seed=n,mode=mode,cv=cv,similarity=diagnose(adjusted))
        if mode!="shared":
            continue
        gate,w,stats=fit_once(base,data["ids"],adjusted,"joint")
        out=dict(base,cfg=data["cfg"],architecture_id=data["architecture_id"],detail_basis=data["basis"],
                 detail_gate=gate,W=w,statistics=stats,ids=data["ids"],experience=ledger.state_dict(),
                 detail_fit="shared",detail_pooling="sum")
        with (d/f"envelope{n}.pt").open("xb") as f:
            torch.save(out,f)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        run(Path(sys.argv[1]),n)

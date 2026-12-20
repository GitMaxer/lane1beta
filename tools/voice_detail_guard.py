"""Cross-validate stability before testing a restricted projector in the runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_detail_fit import timing,prepare
from voice_detail_align import aligned,match
from voice_detail_consolidate import edge,matrices
from rescore_population_credit import require


def readout(base,ids,train,validation,mode):
    import torch
    import torch.nn.functional as F
    ridge=base["statistics"]["ridge"]
    gate=timing(train,ridge)
    def obs(rows):
        x,g,u,y=matrices(rows,ids,gate)
        add=g[...,None]*u[:,None]
        if mode=="history":
            add[:,:,0]=x[:,:,64:128]*u[:,None,0].sign()
            add[:,0]=0
        if mode=="phase":
            add[:,:,0]=F.normalize(x[:,:,64:128]*u[:,None,0].sign()+add[:,:,0],dim=-1)
            add[:,0]=0
        return x.double(),add.flatten(2).double(),y
    old=F.pad(base["W"].double(),(0,len(ids)-len(base["ids"])))
    x,h,y=obs(train)
    target=F.one_hot(y,len(ids)).double()
    target-=target.mean(-1,keepdim=True)
    residual=(target-x@old).flatten(0,1)
    h=h.flatten(0,1)
    gram=h.T@h
    gram.diagonal().add_(ridge)
    delta=torch.linalg.solve(gram,h.T@residual)
    w=torch.cat((old,delta)).float()
    x,h,y=obs(validation)
    decisions=(torch.cat((x,h),-1).float()@w).argmax(-1)
    return decisions==y,gate,w


def run(d,n):
    import torch
    data,base,ledger,rows=prepare(d,n)
    order,_=match(rows)
    rows=aligned(rows,order,"sum",data["basis"]["request"])
    ids=data["ids"]
    for mode in ("locked","history","phase"):
        cv=[]
        for e in sorted(set(map(edge,rows))):
            a=[r for r in rows if edge(r)!=e]
            b=[r for r in rows if edge(r)==e]
            cv.append(readout(base,ids,a,b,mode)[0])
        cv=torch.cat(cv)
        correct,gate,w=readout(base,ids,rows,rows,mode)
        voice.record(stage="retention_cv",seed=n,mode=mode,n=len(rows),train=correct.sum(0).tolist(),
                     cv=cv.sum(0).tolist(),complete=int(cv.all(1).sum()),norm=float(w.norm()))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        run(Path(sys.argv[1]),n)

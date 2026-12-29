"""Actual learned RFC17 source-frame composition; detached measured geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from operator_audit import learned_source,source_readback,transformed
from semantic_operators import OperatorFrame,OperatorMemory
from compositional_routing import CompositionalRouter,restore
from routing_audit import SeparateGramWorld


def run(seed):
    g,source=learned_source(seed)
    store,bindings,_=transformed(g,"A",n=64)
    readback=source_readback(source,store,bindings)
    before=source.checkpoint()
    frame=OperatorFrame.from_modular(source,(source.charts[0].id,))
    assert frame.dim==2 and all(len(f)==1 for f in frame.features)
    rng=np.random.default_rng(seed+1761)
    right=np.column_stack([c.vector for c in frame.channels])
    assert all(c.features==frame.features for c in frame.channels)
    for attempts in range(1,65):
        plane=np.linalg.qr(rng.normal(size=(len(frame.features),2)))[0]
        if np.linalg.cond(plane.T@right)<2.5:break
    else:raise AssertionError("source fixture conditioning")
    w=SeparateGramWorld(frame,seed+2077,plane=plane)
    mats={"p":(np.array([[.91,.24],[-.18,.88]]),np.array([[.91,-.24],[.18,.88]])),
          "q":(np.array([[1.,.04],[.32,.82]]),np.array([[1.,-.04],[-.32,.82]]))}
    b=OperatorMemory(frame,source=source)
    fits=[]
    for a,versions in mats.items():
        for M in versions:
            record=b.fit(a,*w.pairs(M,n=32));assert record["accepted"],record;fits.append(record)
    blob,h=b.checkpoint();r=CompositionalRouter(blob,bank_digest=h,frame_id=frame.id,source_digest=frame.source_digest,policy="fast_guard")
    rows=[];restores=0
    for i in range(48):
        path=tuple(map(str,rng.permutation(["p","q"]+list(rng.choice(["p","q"],size=i%4)))))
        regimes={a:int(rng.integers(2)) for a in mats}
        hints=tuple((a,float(2*regimes[a]-1),float(2*regimes[a]-1)) for a in dict.fromkeys(path))
        x,y=w.path(path,{a:mats[a][regimes[a]] for a in mats},n=24)
        rec=r.observe(r.issue(x,path,hints),y);rows.append(rec)
        if i%16==15:
            checkpoint,k=r.checkpoint()
            r=restore(checkpoint,expected_digest=k,bank_digest=h,frame_id=frame.id,source_digest=frame.source_digest)
            assert r.checkpoint()==(checkpoint,k);restores+=1
    assert source.checkpoint()==before
    assert r._bank.source_blob==before[0]
    return dict(seed=seed,worlds=len(rows),events=len(rows)*24,frame=frame.id,source=frame.source_digest,
                plane_attempts=attempts,readback=readback,source_unchanged=True,restores=restores,
                fits=fits,mse=float(np.mean([x["loss"] for x in rows])),
                raw_mse=float(np.mean([x["raw_loss"] for x in rows])),
                persistence=float(np.mean([x["null"] for x in rows])),
                issued=sum(x["alpha"]>0 for x in rows),records=rows),r.checkpoint()[0]

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path)
    args=p.parse_args();rows=[]
    for seed in (1951,1973):
        r,b=run(seed);rows.append(r)
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
            (args.checkpoint_dir/f"source-{seed}-final.json").write_bytes(b)
        print(json.dumps({k:v for k,v in r.items() if k not in ("records","fits")},indent=2))
    args.out.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()

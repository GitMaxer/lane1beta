from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .semantic_atlas import _sha
from .intrinsic import Evidence,train,evaluate
from .role_discovery import Transition,discover

def worlds(seed,shift=False):
    rng=np.random.default_rng(seed)
    q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    axes=q[:,:12].reshape(64,4,3)
    # close centers; high tangential nuisance but narrow class-specific geometry
    centers=2.2*q[:,12:16].T
    out=[]
    for part in range(4):
        rows=[];pairs=[]
        for i in range(48):
            label=i%4;g=_sha([seed,part,i])
            base=rng.normal(size=3)*[2.2,1.3,.8]
            p=centers[label]+axes[:,label,:]@base+rng.normal(size=64)*.015
            if shift and part in (2,3):p+=q[:,40]*8
            neg=rng.normal(size=64)*.65+q[:,45]*5
            e=Evidence(g,_sha([g,0]),str(label),p)
            n=Evidence(g,_sha([g,1]),None,neg)
            rows.extend((e,n))
            start=rng.normal(size=64)*2
            end=start+q[:,16+label]*3+rng.normal(size=64)*.025
            pairs.append(Transition(Evidence(g,_sha([g,2]),None,start),Evidence(g,_sha([g,3]),None,end)))
        out.append((rows,pairs))
    return tuple(x[0] for x in out),tuple(x[1] for x in out)

def run(seed):
    parts,pairs=worlds(seed);p,r=train(*parts[:3]);held=evaluate(p,*parts)
    shifted,_=worlds(seed,True);sp,sr=train(*shifted[:3]);sh=evaluate(sp,*shifted)
    return {"geometry":r,"held":held,"shift_geometry":sr,"shift_held":sh,
            "roles":discover(*pairs)}

def main():
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--seeds",type=int,nargs="+",default=[2081,2082,2083]);a=a.parse_args()
    o={"scope":"authored synthetic anisotropic geometry and transition directions; not native semantics","seeds":{}}
    for seed in a.seeds:
        r=run(seed);o["seeds"][str(seed)]=r
        print(seed,"geometry",r["geometry"]["rank"],r["geometry"]["metric"],r["geometry"]["qualified"],r["held"]["actual"],
              "shift",r["shift_geometry"]["compression_verified"],r["shift_held"]["actual"],
              "roles",r["roles"]["qualified"],r["roles"]["held_raw"],flush=True)
    a.out.write_text(json.dumps(o,indent=2,allow_nan=False))
if __name__=="__main__":main()

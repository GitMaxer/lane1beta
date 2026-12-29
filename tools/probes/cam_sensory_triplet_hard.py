"""Fresh locked-policy hard control: shared majority versus source change."""
import argparse,gzip,json,math,hashlib
from pathlib import Path
import numpy as np
from ziwago.research.cam_sensory_anchor import SensoryPolicy
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_sensory_triplet_probe import read_triplets,build,bits,FIELDS,KINDS

def run(dev):
    source=runtime_source_sha256();assert dev["source_sha256"]==source
    policies={k:SensoryPolicy("triplet_admit",.5,.005,triplet_kind=k,**{f:v["best"][f] for f in FIELDS}) for k,v in dev["calibration"].items()}
    rows=[]
    for seed,width,load in ((2293,32,32),(2297,128,64)):
        for scenario in ("cluster","mixed"):
            h,x,writes,bank=build(seed,width,load,scenario)
            bank=[dict(r,writer_bits=bits(r["writer_bits"]),writer_width=len(r["writer_bits"])) for r in bank]
            y=x[:load].astype(np.float64);d=np.sum((y[:,None,:]-y[None,:,:])**2,axis=-1);np.fill_diagonal(d,np.inf);near=np.argmin(d,axis=1)
            rng=np.random.default_rng(seed+width*1000+100000*(scenario=="mixed"))
            eps=rng.normal(size=(load,3,width)).astype(np.float32)
            es=rng.normal(size=(load,width)).astype(np.float32)
            panels=[]
            for regime in ("independent","correlated","repeat"):
                cases=[]
                for i in range(load):
                    a=(x[i]+.35*eps[i,0]).astype(np.float32)
                    b=a.copy() if regime=="repeat" else (x[i]+.35*(.9*eps[i,0]+math.sqrt(1-.9**2)*eps[i,1]) if regime=="correlated" else x[i]+.35*eps[i,1]).astype(np.float32)
                    pos=i%3;j=int(near[i]);same=(x[i]+1.3*eps[i,2]).astype(np.float32);different=(x[j]+.35*es[i]).astype(np.float32)
                    for variant,c,label in (("weak_same",same,writes[i]["eid"]),("strong_conflict",different,"conflict")):
                        q=[a.copy(),b.copy()];q.insert(pos,c)
                        indices=[i,i];indices.insert(pos,i if variant=="weak_same" else j)
                        cases.append((q,label,tuple(indices),len(cases),dict(variant=variant,minority_position=pos,source=i,alternate=j)))
                arms={};common=None
                for name,p in policies.items():
                    w,a=read_triplets(h,cases,p);arms[name]=a
                    if common is None:common=w
                    else:assert w==common
                panels.append(dict(regime=regime,labels=[q[1] for q in cases],cases=[q[-1] for q in cases],witnesses=common,arms=arms))
            rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
            print("HARD",seed,scenario,flush=True)
    return dict(status="ACTUAL_NATIVE_SENSORY_TRIPLET_HARD",source_sha256=source,policies={k:v["best"] for k,v in dev["calibration"].items()},fixtures=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.dev.read_bytes());result=run(json.loads(buf));result["dev_sha256"]=hashlib.sha256(buf).hexdigest()
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

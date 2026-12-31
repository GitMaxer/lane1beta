"""Exploratory post-optimization challenge: fresh laws, noisy observations.
Not part of the preregistered exact-law gate and not native evidence.
"""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from position_audit import pinned, structured, make_splits, audit_paths
from position_operators import PositionBank

def run(root):
    rows=[]
    for src,seed in zip((3013,3041,3067),(2317,2321,2333)):
        x=pinned(root,f"results/projected-{src}.npy"); law=structured(seed)
        clean=make_splits(x,law,seed,"structured")
        for amplitude in (.005,.02,.08,.20):
            rng=np.random.default_rng(seed+700)
            noisy=[]
            for split in clean:
                bs=[]
                for b in split:
                    noise=rng.normal(size=b.y.shape)
                    noise/=np.linalg.norm(noise,axis=1,keepdims=True)
                    y=b.y+amplitude*noise
                    y*=np.linalg.norm(b.y,axis=1,keepdims=True)/np.linalg.norm(y,axis=1,keepdims=True)
                    bs.append(replace(b,y=y))
                noisy.append(bs)
            bank=PositionBank(*noisy)
            metrics=audit_paths(bank,x,law,seed)
            rows.append({"source":src,"law":seed,"amplitude":amplitude,"accepted":bank.accepted,
                         "kind":bank.kind,"radius_proxy":bank.radius,"coverage":metrics["coverage"]["positional"],
                         "path_mse":metrics["path_mse"]["positional"],"static_mse":metrics["path_mse"]["static"],
                         "coefficients":bank.receipt()["coefficients"]})
    return {"scope":"exploratory post-optimization synthetic endpoint noise; clean detached hold paths; not preregistered or native","rows":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--blue-root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); r=run(a.blue_root); a.out.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))

"""Reproducible detached RFC20 comparison on pinned Blue source projections."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from position_operators import HopBatch, PositionBank, digest

PINS={
"results/octonion.npy":"4d3a061ab8c65211fd72e09cec09847e9e423076d46998c34197a3bbcfae6eb0",
"deep_path_results/position6.npy":"a6a47d0027bc61f12ab6ffc9848aa7e7573590d515fef9e61df93f8c58419dd8",
"results/projected-3013.npy":"5114910af8102979eb7e61cac96d949c4e201afa0e030fbd7bbd30834a9c0f78",
"results/projected-3041.npy":"100f081747ec5fc68ff09fa7a925c17d65764120af67ac04b1e14b71bfc8edbd",
"results/projected-3067.npy":"e6972c3052648fb4aa667892a06f92a3103078b420abe7034a6e661106ca6cff",
}

def pinned(root,name):
    f=root/name
    if hashlib.sha256(f.read_bytes()).hexdigest()!=PINS[name]:
        raise ValueError(f"source pin mismatch: {name}")
    return np.load(f,allow_pickle=False).astype(np.float64)

def rotation(rng,d,angle):
    b,_=np.linalg.qr(rng.normal(size=(d,2)))
    c,s=np.cos(angle),np.sin(angle)
    return np.eye(d)+b@(np.array([[c,-s],[s,c]])-np.eye(2))@b.T

def structured(seed,d=24):
    rng=np.random.default_rng(seed)
    maps=[rotation(rng,d,.9+.2*a) for a in range(4)]
    p=rotation(rng,d,.8)
    return {(a,t):maps[a]@np.linalg.matrix_power(p,t) for a in range(4) for t in range(6)}

def make_splits(x,law,seed,kind):
    rng=np.random.default_rng(seed)
    splits=[[],[],[]]
    for p in range(6):
        observed=[*range(4)] if p==0 else [p%4,(p+1)%4]
        if kind=="blue":
            cells=[observed, [a for a in range(4) if a not in observed], [a for a in range(4) if a not in observed]]
        else:
            cells=[observed if p<=2 else [], list(range(4)) if p==3 else [], list(range(4)) if p==4 else []]
        for s,actions in enumerate(cells):
            for a in actions:
                for w in range(2 if s==0 else 1):
                    lo=[0,384,576][s]+192*w
                    ids=rng.choice(np.arange(lo,lo+192),96,replace=False)
                    key=f"{seed}:{s}:{a}:{p}:{w}"
                    src=tuple(f"{seed}:source:{i}" for i in ids)
                    y=x[ids]@law[a,p]
                    if kind=="random":
                        y=x[rng.choice(np.arange(lo,lo+192),96,replace=False)]
                    elif kind=="expansion":
                        y=y*1.5
                    splits[s].append(HopBatch(key,key,str(a),p,src,tuple(f"{key}:{i}" for i in ids),
                        digest({"fixture":kind,"key":key,"sources":src}),x[ids],y))
    return splits

def audit_paths(bank,x,law,seed):
    rng=np.random.default_rng(seed+9182)
    methods=["persistence","static","cell","positional","oracle"]
    errors={k:[] for k in methods}; coverage={k:0 for k in methods}; works={k:[] for k in methods}
    gram=norm=prefix=permutation=0.; repeated=0; cells=0; cell_errors=[]
    for p in range(6):
        for a in range(4):
            if (str(a),p) not in bank.models["cell"].actions:
                cells+=1
                if bank.accepted and p<=bank.max_position:
                    q=bank.models[bank.kind].hop(x[768:792],str(a),p)[0]
                    cell_errors.append(float(np.mean(np.sum((q-x[768:792]@law[a,p])**2,axis=1))))
    for n in range(1,7):
        for i in range(12):
            ids=rng.choice(np.arange(768,1024),24,replace=False)
            start=x[ids]; aa=tuple(str(a) for a in rng.integers(0,4,n))
            if i==0: aa=tuple(str(j%4) for j in range(n))
            if i==1: aa=("2",)*n
            if len(set(aa))<len(aa): repeated+=1
            truth=start
            for p,a in enumerate(aa): truth=truth@law[int(a),p]
            out,receipt=bank.predict(start,aa)
            # fixed complete-path coverage; missing cell = persistence, never partial credit.
            for k in methods:
                work=0; ok=True
                if k=="persistence": y=start
                elif k=="oracle": y=truth; work=24*24*n
                elif k=="positional":
                    y=out; ok=receipt["accepted"]; work=receipt["multiplies_per_vector"]
                else:
                    m=bank.models[k]; y=start
                    ok=all(m.supports(a,p) for p,a in enumerate(aa))
                    if ok:
                        for p,a in enumerate(aa):
                            y,c=m.hop(y,a,p); work+=c
                coverage[k]+=int(ok); works[k].append(work)
                errors[k].append(float(np.mean(np.sum((truth-y)**2,axis=1))))
            gram=max(gram,float(np.max(np.abs(out@out.T-start@start.T))))
            norm=max(norm,float(np.max(np.abs(np.linalg.norm(out,axis=1)-np.linalg.norm(start,axis=1)))))
            if n>1 and receipt["accepted"]:
                old,r=bank.predict(start,aa[:-1])
                assert r["accepted"]
                prefix=max(prefix,float(np.max(np.abs(old-receipt["trace"][-2]))))
    start=x[768:792]
    f,fr=bank.predict(start,("0","1","2"))
    r,rr=bank.predict(start,("2","1","0"))
    permutation=float(np.mean(np.linalg.norm(f-r,axis=1))) if fr["accepted"] and rr["accepted"] else None
    return {"paths":72,"repeated_action_paths":repeated,"held_cells":cells,"predicted_held_cells":len(cell_errors),
        "held_cell_mse":float(np.mean(cell_errors)) if cell_errors else None,
        "max_gram_error":gram,"max_norm_error":norm,"max_prefix_error":prefix,"order_distance":permutation,
        "path_mse":{k:float(np.mean(v)) for k,v in errors.items()},
        "coverage":{k:v/72 for k,v in coverage.items()},"mean_multiplies_per_vector":{k:float(np.mean(v)) for k,v in works.items()}}

def run(root,checkpoint_dir=None):
    octs=pinned(root,"results/octonion.npy"); phase=pinned(root,"deep_path_results/position6.npy")
    law_blue={(a,p):octs[a+1].T@phase[p].T for a in range(4) for p in range(6)}
    output={"source_pins":PINS,"scope":"archived source vectors + constructed paired endpoints, not native trajectories","panels":[]}
    def panel(x,law,seed,kind,name,paths=True):
        splits=make_splits(x,law,seed,kind); bank=PositionBank(*splits)
        entry={"panel":name,"seed":seed,"fit_batches":len(splits[0]),"select_batches":len(splits[1]),"cal_batches":len(splits[2]),**bank.receipt()}
        if paths:
            entry.update(audit_paths(bank,x,law,seed))
            cp=bank.checkpoint(); rebuilt=PositionBank.replay(cp,cp["sha256"])
            entry["checkpoint_sha256"]=cp["sha256"]
            entry["replay_exact"]=rebuilt.receipt()==bank.receipt()
            if checkpoint_dir:
                checkpoint_dir.mkdir(parents=True,exist_ok=True)
                (checkpoint_dir/f"{name}.json").write_text(json.dumps(cp,separators=(",",":")))
        output["panels"].append(entry)
        return entry
    pilot=pinned(root,"results/projected-3013.npy")
    pilot_law=structured(2297)
    panel(pilot,pilot_law,2297,"structured","pilot")
    for xseed,seed in zip((3013,3041,3067),(2303,2309,2311)):
        x=pinned(root,f"results/projected-{xseed}.npy")
        panel(x,law_blue,xseed,"blue",f"blue-{xseed}")
        panel(x,structured(seed),seed,"structured",f"structured-{seed}")
    panel(pilot,pilot_law,2299,"random","negative-random",False)
    panel(pilot,pilot_law,2301,"expansion","negative-expansion",False)
    panel(pilot,{(a,p):pilot_law[a,0] for a in range(4) for p in range(6)},2302,"structured","negative-static",False)
    good=output["panels"][1:7]; negatives=output["panels"][7:]
    output["gates"]={
        "held_paths":all(p["accepted"] and p["coverage"]["positional"]==1 and p["path_mse"]["positional"]<.1*min(p["path_mse"][k] for k in ("static","cell","persistence")) for p in good),
        "gram_prefix_order":all(p["max_gram_error"]<1e-8 and p["max_prefix_error"]<1e-12 and p["order_distance"]>.01 for p in good),
        "hypothesis_selection":all(p["kind"]==("indexed" if p["panel"].startswith("blue") else "power") for p in good),
        "negatives":all(not p["accepted"] for p in negatives),
        "replay":all(p["replay_exact"] for p in good),
        "structured_compaction":all(p["coefficients"]["power"]<p["coefficients"]["static"] and p["mean_multiplies_per_vector"]["positional"]<p["mean_multiplies_per_vector"]["static"] for p in good if p["panel"].startswith("structured")),
    }
    output["pass"]=all(output["gates"].values())
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--blue-root",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint-dir",type=Path)
    a=p.parse_args()
    result=run(a.blue_root,a.checkpoint_dir)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps({"gates":result["gates"],"panels":[{"panel":p["panel"],"accepted":p["accepted"],"kind":p["kind"],"path_mse":p.get("path_mse"),"coefficients":p["coefficients"],"mean_work":p.get("mean_multiplies_per_vector")} for p in result["panels"]]},indent=2))
    raise SystemExit(0 if result["pass"] else 1)

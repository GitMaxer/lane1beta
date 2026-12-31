"""Can actual native BPE-derived observed views qualify VASA geometry?
Source-disjoint authored input; no inferred role labels fed to geometry.
Separate easy mention-structure and hard semantic contrast. Source facts
are declared external evidence; geometry can fail without losing B facts.
"""
from pathlib import Path
import argparse,json
from collections import Counter
import numpy as np
from ..hmce.vsa2_projector.role_order_producer import sequence_feature
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,paired,read_packet,report,target
from ..hkb.trajectory import freeze
from ..hkb.contract import decode,LABELS
from .benchmark_scope_operator import Native,NAMES,ASSETS
from .benchmark_scope_polarity import corpus,SEEDS

MODES=("stock_analog","ordered","topology","position_map")
STATE={8:(1.,0.,0.),9:(0.,1.,0.)}


def feature(x,mode):
    if mode!="position_map":return sequence_feature(x,mode)
    a=np.asarray(x,float);a=a/np.linalg.norm(a,axis=1,keepdims=True)
    pos=np.rint(np.linspace(0,7,len(a))).astype(int)
    out=np.zeros(64)
    for row,i in zip(a,pos):
        r=np.random.default_rng(19731+int(i))
        out+=row[r.permutation(64)]*r.choice((-1,1),size=64)
    norm=np.linalg.norm(out)
    return tuple(map(float,out/norm)) if norm>1e-12 else None


def make(n,seed):
    data,_,_=corpus(n,seed)
    positives={k:[r.views for r in data[k] if r.orientations==(0,0)] for k in ("fit","cal","test")}
    pool=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1]
    pool=np.random.default_rng(seed+49133).permutation(pool)
    assert len(pool)>=336
    fresh=pool[144:336].reshape(48,4)
    contrasts={k:{"cal":[],"test":[]} for k in ("easy","hard")}
    for i,(a,b,c,d) in enumerate(fresh):
        part="cal" if i<24 else "test"
        easy=f"{a} visited {b}; {c} greeted {d}."
        hard=f"{a} resembled {b}; {b} admired {a}." if part=="cal" else f"{a} equaled {b}; {b} resembled {a}."
        for k,text in (("easy",easy),("hard",hard)):
            contrasts[k][part].append(n.views(n.ids(text)))
    return positives,contrasts


def flat_fit(fit,cal,neg):
    if not fit:return None
    t=np.asarray(fit)
    def score(x):return float(np.linalg.norm(t-np.asarray(x),axis=1).min()) if x is not None else float("inf")
    pos=[score(x) for x in cal];bad=[score(x) for x in neg]
    feasible=[v for v in pos if np.isfinite(v) and all(v<b for b in bad)]
    return (t,max(feasible)) if feasible else None


def flat_eval(model,rows):
    if model is None:return 0
    t,threshold=model
    return int(sum(x is not None and np.linalg.norm(t-np.asarray(x),axis=1).min()<=threshold for x in rows))


def run(seed,mode,contrast,positive,negative):
    pp={k:[feature(x,mode) for x in a] for k,a in positive.items()}
    nn={k:[feature(x,mode) for x in a] for k,a in negative.items()}
    flat=flat_fit([x for x in pp["fit"] if x is not None],pp["cal"],nn["cal"])
    stats=dict(seed=seed,mode=mode,contrast=contrast,available={k:sum(x is not None for x in a) for k,a in pp.items()},
        available_negative={k:sum(x is not None for x in a) for k,a in nn.items()},
        flat_held_known=flat_eval(flat,pp["test"]),flat_held_ood=flat_eval(flat,nn["test"]))
    body=KnowledgeBody("bpe-observed",[f"obs-{i}" for i in range(72)]+[f"held-{i}" for i in range(24)]+["sensor"],
                       {"sense":ROLES})
    c=ExperienceCore(body,"actual-BPE-geometry",scope=HOME[0])
    parts=[];counter=0
    for part,views in enumerate((pp["fit"],pp["cal"],nn["cal"])):
        rows=[]
        for i,v in enumerate(views):
            identity=f"obs-{counter}";counter+=1
            if v is None:continue
            pkt=paired(identity,f"group-{identity}","fit" if part==0 else "validate",identity,"sense","sensor",{},STATE)
            rows.append(Experience(pkt,"native-BPE-observed-view",v))
        parts.append(tuple(rows))
    try:
        r=c.acquire(HOME[1],"native-BPE-observed-view",*parts,expected_digest=c.digest())
    except ValueError as e:
        stats.update(status="refused",reason=str(e),fact_writes=0,geometry=False)
        return stats
    stats.update(status=r["status"],geometry=r["geometry_changed"],fact_writes=r["fact_writes"],geometry_report=r["geometry"])
    cat,_=c.views()
    def evaluate(rows):
        count=Counter()
        for v in rows:
            count["feature_missing" if v is None else cat.route(v,HOME[1]).status]+=1
        return dict(count)
    stats["held_known"]=evaluate(pp["test"]);stats["held_ood"]=evaluate(nn["test"])
    if r["geometry_changed"]:
        c.revise(tuple(report(f"held-obs-{i}",g,f"held-{i}",STATE) for i in range(24) for g in ("r","b")),
                 expected_digest=c.digest())
        cb,maps,_=calibration(seed);prog=freeze(cb,HOME,("a","b"));path=PATHS[0];truth=target(STATE,path,maps)
        good=0;status=Counter()
        for i,x in enumerate(pp["test"]):
            if x is None:continue
            f=c.read(read_packet(f"held-{i}"),x,prog,path)
            status[f.status]+=1
            if f.status=="inferred":
                out=dict(decode(f.trajectory)["inferred"])
                for k,v in truth.items():np.testing.assert_allclose(out[LABELS[k]],v,atol=1e-10)
                good+=1
        stats["actual_held_trajectory"]=good;stats["read_status"]=dict(status)
    return stats


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS);a=cli.parse_args()
    output=dict(scope="actual_native_BPE_observed_numeric_views_unlabeled_VASA_birth_shared_ExperienceCore",
                assets=ASSETS,panels=[])
    for seed in a.seeds:
        native=Native(a.assets,seed);p,ns=make(native,seed)
        for contrast,negative in ns.items():
            for mode in MODES:
                r=run(seed,mode,contrast,p,negative)
                r["encoder_pins"]=native.pins();assert native.initial==native.pins()
                output["panels"].append(r)
                print(seed,contrast,mode,r["status"],r.get("held_known"),r.get("held_ood"),r["flat_held_known"],r["flat_held_ood"],flush=True)
    a.out.write_text(json.dumps(output,indent=2,sort_keys=True,default=lambda x:x.item() if isinstance(x,np.generic) else x)+"\n")

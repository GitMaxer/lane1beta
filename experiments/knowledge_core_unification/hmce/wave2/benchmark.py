"""Predeclared authored/synthetic multimodal probe. No native claims.

Independent scene groups, 5 distinct modalities per scene. A single binary
latent is mapped to two arbitrary ontology labels in a controlled family.
No class bits in input metadata; views generated from independent noise.
"""
from collections import Counter
import json
from hashlib import sha256
import numpy as np
from multimodal import View, Record, Packet, TypingCore, LABELS

# These names are deliberately arbitrary stand-ins for a synthetic binary typing
# task, NOT proof that real sensors infer these grammatical/pragmatic concepts.
PRIMARY="pragmatics.warning"
SECONDARY="role.agent"
LABEL_PAIR=(PRIMARY,SECONDARY)
MODES=("sensor","quantity","relation","trajectory","text")

def tp(x): return tuple(float(z) for z in x)

def scene(rng,y,z,j,law,ood=False):
    # Sensor: sparse or dense mixed latent law. Non-overlapping train/test
    # identities are independent continuous random nuisance vectors.
    a=rng.normal(0,.65,64)
    a+=y*law[0]+z*law[1]
    if ood:a+=rng.choice((-12.,12.),size=64)
    # Numeric is value/uncertainty in real units; arbitrary unit representation
    # alternates, including unseen unit mm at test. No category field is passed.
    v=max(.01,2.1+y*.85+rng.normal(0,.35))
    if ood:v+=35.
    factor=(1.,100.,1000.)[j%3];u=("m","cm","mm")[j%3]
    q=View("quantity",(float(v*factor),u,float(.08*factor)))
    # Relational direction is an ordered pair, not a bag; both role directions
    # share the same displacement magnitude and nuisance identity.
    b=rng.normal(0,.45,32);delta=z*law[2]+rng.normal(0,.25,32)
    if ood:b+=30.
    r=View("relation",(tp(b-delta/2),tp(b+delta/2)))
    # Time-series physical order and relative timing; no category field.
    t=np.cumsum(rng.uniform(.10,.24,10))+rng.uniform(0,40)
    v=rng.normal(0,.3,10)+y*.7*(t-t.mean())/(t[-1]-t[0])+rng.uniform(-1,1)
    if ood:v+=25.
    tr=View("trajectory",(tp(t),tp(v)))
    # Different authored content nouns across partitions; shared lexical cue.
    words=("an alarm indicates an irregular reading" if y==1 else "a routine measurement reports a normal reading")
    text=View("text",(words+" "+str(j),))
    return (View("sensor",tp(a)),q,r,tr,text)

def world(seed,world_kind="sparse",shuffle=False,n_fit=64,n_sel=32,n_cal=32,n_test=48):
    rng=np.random.default_rng(seed)
    law=np.zeros((3,64))
    if world_kind=="sparse":
        idx=rng.permutation(64);law[0,idx[:4]]=1.15*rng.choice((-1,1),4);law[1,idx[4:8]]=1.15*rng.choice((-1,1),4)
        law[2,:4]=1.25*rng.choice((-1,1),4)
    elif world_kind=="dense":
        law[:2]=rng.normal(0,.30,(2,64));law[2,:32]=rng.normal(0,.38,32)
    else:raise ValueError("world")
    law=(law[0],law[1],law[2,:32])
    rows=[];test=[]
    counts=(("fit",n_fit),("select",n_sel),("cal",n_cal),("test",n_test))
    j=0
    for split,n in counts:
        # Balanced factor pair grid within every split, shuffled chronology.
        pairs=[(1 if i&1 else -1,1 if i&2 else -1) for i in range(n)]
        rng.shuffle(pairs)
        for i,(y,z) in enumerate(pairs):
            views=scene(rng,y,z,j,law);group=f"{seed}/{split}/{i}";j+=1
            if split=="test":
                test.append((group,views,y,z));continue
            for v in views:
                labels=((PRIMARY,y),(SECONDARY,z)) if v.kind=="sensor" else (
                    ((SECONDARY,z),) if v.kind=="relation" else ((PRIMARY,y),))
                rows.append(Record(group+"/"+v.kind,group,0,split,v,labels))
    # OOD examples explicit withhold on CAL, separate from held nuisance tests.
    for i in range(8):
        views=scene(rng,1,-1,j,law,ood=True);j+=1
        g=f"{seed}/cal-withhold/{i}"
        for v in views[:-1]:
            labels=((PRIMARY,0),(SECONDARY,0)) if v.kind=="sensor" else (((SECONDARY,0),) if v.kind=="relation" else ((PRIMARY,0),))
            rows.append(Record(g+"/"+v.kind,g,0,"cal",v,labels))
    ood=[scene(rng,1,1,j+i,law,ood=True)[:-1] for i in range(16)]
    if shuffle:
        # Permute by scene within each split, preserving cross-modal
        # correlation in teacher labels, not granting any test information.
        rng2=np.random.default_rng(seed+991)
        from dataclasses import replace
        for split in ("fit","select","cal"):
            groups=sorted({r.group for r in rows if r.split==split and all(y for _,y in r.labels)})
            perm=list(groups);rng2.shuffle(perm)
            src={(r.group,r.view.kind):r.labels for r in rows}
            mapping=dict(zip(groups,perm))
            rows=[replace(r,labels=src[mapping[r.group],r.view.kind]) if r.group in mapping else r for r in rows]
    return rows,test,ood

def outcome(c,y):
    return "correct" if c.sign==y else "wrong" if c.sign else c.status

def assess(core,tests,ood):
    counts=Counter();raw=[];idx=[LABELS.index(l) for l in LABEL_PAIR]
    for g,vs,y,z in tests:
        allr=core.predict(Packet("held",g,vs));single=core.predict(Packet("held",g,vs[:1]))
        crossed=core.predict(Packet("held",g,(vs[0],vs[1],vs[2],vs[3]))) # no text
        for arm,r in (("fused",allr),("sensor",single),("nontext",crossed)):
            cs=[r.cells[k] for k in idx]
            for i,(c,t) in enumerate(zip(cs,(y,z))):counts[f"{arm}:{i}:{outcome(c,t)}"]+=1
            counts[f"{arm}:both_exact"]+=all(c.sign==t for c,t in zip(cs,(y,z)))
        for v,(_,cells) in zip(vs,allr.views):
            for i,t in enumerate((y,z)):
                # Evaluate only explicitly supported axes for that modality.
                if v.kind=="sensor" or (v.kind=="relation" and i==1) or (v.kind not in ("sensor","relation") and i==0):
                    counts[f"view:{v.kind}:{i}:{outcome(cells[idx[i]],t)}"]+=1
        raw.append([g,y,z,[(c.status,c.margin,c.distance) for c in allr.cells if c.status!="unknown"]])
    for j,vs in enumerate(ood):
        r=core.predict(Packet("ood",str(j),vs))
        counts["ood_admitted"]+=sum(bool(c.sign) for c in r.cells)
        counts["ood_checks"]+=2
    # Conflicting independently observed sensory/quantity reports should not
    # silently collapse into majority 'truth'. Actual chart admissions counted.
    foils={}
    for g,vs,y,z in tests:
        if core.predict(Packet("foil",g,(vs[1],))).cells[idx[0]].sign==y:foils[y]=vs[1]
    for j,(g,vs,y,z) in enumerate(tests):
        alt=foils.get(-y)
        if alt is None:continue
        one=core.predict(Packet("conflict",g,(vs[0],)))
        if one.cells[idx[0]].sign!=y:continue
        both=core.predict(Packet("conflict",g,(vs[0],alt)))
        counts["conflict_applicable"]+=1;counts["conflict_refused"]+=both.cells[idx[0]].status=="conflict"
    return dict(counts),sha256(json.dumps(raw,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def run():
    data=[]
    for seed in (8209,8219):
        for kind in ("sparse","dense"):
            rows,tests,ood=world(seed,kind)
            shuffled,_,_=world(seed,kind,True)
            for mode in ("adaptive","dense","shuffle"):
                core=TypingCore(shuffled if mode=="shuffle" else rows,mode="dense" if mode=="dense" else "adaptive")
                c,h=assess(core,tests,ood)
                widths={k[0]+"/"+k[1]:v.width for k,v in core._channels.items()}
                data.append(dict(seed=seed,world=kind,mode=mode,split_counts=dict(Counter(r.split for r in rows)),
                    test_scenes=len(tests),widths=widths,ready=sum(v.ready for v in core._channels.values()),
                    active_coeff=sum(widths.values()),retained_fullspace_scalars=2*64*sum(v.width>0 for v in core._channels.values()),
                    counts=c,held_sha256=h,model_pin=core.pin))
    return dict(scope="controlled multimodal fixture, not true cognitive labels or native learning",rows=data)
if __name__=="__main__":print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))

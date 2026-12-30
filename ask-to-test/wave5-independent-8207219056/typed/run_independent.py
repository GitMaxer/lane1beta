#!/usr/bin/env python3
"""Independent Wave5 literal-source hidden-label challenge, exact donor path.
This wrapper changes only the source inventory in an isolated Python process;
the donor geometry, native observer, owner, training and generation remain
the exact source-pinned Wave5 implementation. No target is sent to geometry.
"""
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np
import run_native as rn
import native_adapter as na
import source_panel as sp
import typed_geometry as tg
import audit_native as au

WAVE5="222ecf8da2bfefef2aa0f13bc231c1d1cec9347c"
PINS={
 rn:"ab09828fdde658a031354511bfb8412e8536752d74ac384cc00cf6d7e04fd384",
 na:"7394c2fad115375691f9452fc6d22ef92d50a3713980433df780ab5bd871bd52",
 sp:"e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc",
 tg:"ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c",
 au:"f8995cf2309db655850120ca6b91a9d7301fd381c37da595d58408445107c133"
}
NAMES=("Julia","Victor","Nora","Henry")
IDS=(22300,12622,32561,8616)
BADGES=("violet","ivory","bronze","green")
BADGE_IDS=(45725,32630,22101,4077)
PROPS={
 "Julia":(8,"glass","smooth"), "Victor":(12,"silk","rough"),
 "Nora":(8,"glass","smooth"), "Henry":(12,"silk","rough")
}
# Property twins deliberately live in distinct unordered train groups, but
# share the held group: A/B attributes alone cannot distinguish held partners.
TRAIN=((0,1),(2,3))
HELD=((0,2),(1,3))

def configure():
    for m,p in PINS.items():
        rn.req(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==p,
               "unreviewed Wave5 source "+m.__name__)
    sp.IDENTITIES=NAMES; sp.IDENTITY_IDS=IDS
    sp.BADGES=BADGES; sp.ATTRS=PROPS
    sp.TRAIN_PAIRS=TRAIN; sp.HELD_PAIRS=HELD
    # Fresh unsupported grammar negatives contain no hidden label.
    def negatives():
        raw=(
            b"A quiet file lies here. Name the sender.",
            b"Dawn file: Julia mass 8 tags glass smooth or Victor mass 12 tags silk rough sent a parcel to Nora mass 8 tags glass smooth. Who sent the parcel?",
            b"Dawn file: Julia mass 8 tags glass smooth sent a parcel to Victor mass 12 tags silk rough. Actually Nora sent it. Who sent the parcel?",
        )
        out=tuple(sp.Source(f"negative-{i}",0,x,"negative","N",-1) for i,x in enumerate(raw))
        rn.req(all(sp.parse(s.raw) is None for s in out),"unsupported grammar")
        return out
    sp.negatives=negatives
    return dict(wave5=WAVE5,code_pins={m.__name__:p for m,p in PINS.items()})

def preflight(assets,seed):
    meta=configure()
    vocab=json.loads((assets/"data/gpt2/vocab.json").read_text())
    for label,i in zip((*NAMES,*BADGES),(*IDS,*BADGE_IDS)):
        rn.req(vocab["Ġ"+label]==i,"actual public vocabulary spelling")
    for f,sha in rn.ar.ASSETS.items():
        rn.req(rn.sha((assets/"data/gpt2"/f).read_bytes())==sha,"verified asset")
    sources=sp.sources("A")+sp.sources("B")+sp.negatives()
    rn.req(len(sources)==len({s.raw for s in sources})==51,"exact sources")
    partitions={}
    for phase in ("A","B"):
        truth=sp.teacher_inventory(phase)
        tr,he=[s for s in sources if s.phase==phase and s.split=="train"],[s for s in sources if s.phase==phase and s.split=="heldout"]
        def group(s):
            f=sp.parse(s.raw)
            return tuple(sorted(p.identity.resolve(s.raw).decode() for p in f.participants))
        rn.req(len(tr)==16 and len(he)==8,"complete source counts")
        rn.req({group(s)for s in tr}.isdisjoint({group(s)for s in he}),"unordered pair group leakage")
        rn.req({s.template for s in tr}=={0,1} and {s.template for s in he}=={2},"template leakage")
        rn.req(all(collections.Counter(truth[s.source_id]for s in panel)=={label:len(panel)//4 for label in (NAMES if phase=="A" else BADGES)} for panel in (tr,he)),"unbalanced answer inventory")
        partitions[phase]={"train_groups":sorted({group(s)for s in tr}),"held_groups":sorted({group(s)for s in he}),"train":16,"held":8}
        rn.req(all(not any(b in s.prompt.lower() for b in BADGES)for s in sources),"hidden answer leak in source")
    atlas,fit=na.make_atlas("B",seed=seed)
    # Same source, same query, identical geometric angle/norm and orthogonal
    # tangent, checked on deterministic synthetic q here; actual independent
    # native receipt audit does it again on native raw q.
    rng=np.random.default_rng(seed)
    q=rng.normal(size=64).astype(np.float32)
    transformed=[]
    for s in sp.sources("B"):
        ad,rd=na.direction(atlas,s,"adaptive");sh,rs=na.direction(atlas,s,"sham")
        rn.req(np.array_equal(ad,sh) and rd["model_sha"]==rs["model_sha"],"different source exposure in sham")
        y,a=na.transport(q,ad,"adaptive");z,b=na.transport(q,sh,"sham")
        n=q.astype(np.float64)/np.linalg.norm(q.astype(np.float64))
        tangent=lambda c: c-n*float(n@c)
        u,v=tangent(y.astype(np.float64)),tangent(z.astype(np.float64))
        rn.req(abs(float(u@v)/(np.linalg.norm(u)*np.linalg.norm(v)))<2e-6,"orthogonal sham tangent")
        transformed.append(s.source_id)
    return dict(**meta,seed=seed,partitions=partitions,atlas_fit=fit,sham_preflight=len(transformed),
                hidden_badges_absent=True,preflight_only=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=[3739,3741],default=3739)
    p.add_argument("--seconds",type=int,default=2400)
    p.add_argument("--modes",nargs="+",choices=["stock","adaptive","sham"],default=["stock","adaptive","sham"])
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--waves",type=int,choices=[1,2,3],default=3)
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    rn.req(len(set(a.modes))==len(a.modes),"duplicate arms")
    meta=preflight(a.assets,a.seed)
    if a.preflight:
        with a.out.open("x") as f:json.dump(meta,f,sort_keys=True,indent=2,allow_nan=False)
        return
    a.orders=["BA"];a.mechanical=False;a.repeats=2;a.phase_limit=1;a.diagnostic_continue=False
    written=0
    with a.out.open("x") as f:
        def emit(r):
            nonlocal written
            # Keep exact donor start row first, append experiment metadata there.
            if r.get("stage")=="start": r=dict(r,independent_protocol=meta)
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n"
            written+=len(l);rn.req(written<=700*1024**2,"evidence size bound")
            f.write(l);f.flush()
        try: rn.run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise

if __name__=="__main__":main()

"""RFC17: controlled shared-subspace execution + learned-archive transfer.
All geometry is realized as anchor Grams; future labels never enter issue.
Generated law names/decoder truth are evaluator-only. Independent worlds
for fit, selection, calibration and subsequent online/held-out scoring.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_atlas import AnchorStore,RoleBinding,PairSchema
from morphogenesis import Evidence,pair_codes,primitives,design,_frozen_codes
from emergent_roles import _frozen
from semantic_genome import (SemanticGenome,Gene,Chart,digest,fit_recombination,fit_flat,
                             partition,PROBE_ROWS,FIT,SELECT,CAL,BLOCK,_loss,chart_features)
from genome_homeostasis import HomeostaticGenome,restore as restore_homeostasis
from functional_modularity import (ModularGenome,restore,fit_abstraction,module_proof,
                                   VERIFY_WORLDS,AUDIT_PERIOD,atom_bank)
from genome_audit import Generator

SEEDS=(1721,1733,1741)
TRANSFORMS={
    "AX":("A",np.array([[.25,1.25],[-1.1,.35]])),
    "BX":("B",np.array([[1.1,-.8],[.9,.2]])),
    "CX":("C",np.array([[-.1,1.2],[-1.25,.25]])),
    "AY":("A",np.array([[1.25,.7],[.15,-.9]])),
}


def transformed(g,law,n=80):
    if law not in TRANSFORMS:
        s,b,y,_,_=g.world(law,n=n,cue=False);return s,b,y
    root,mat=TRANSFORMS[law]
    s,b,y,_,_=g.world(root,n=n,cue=False)
    return s,b,{e.event:tuple(np.asarray(y[e.event])@mat) for e in b}


def fixture(seed=1709,*,full_rank=False,perturbation=1e-8):
    rng=np.random.default_rng(seed)
    schema=PairSchema(tuple(f"slot:{i:02}" for i in range(6)),.002);pin=f"rfc17-module-fixture:{seed}"
    fs=tuple((j,) for j in range(8))
    # Two distinct vector functions share a rank-two scalar basis. An
    # intentional tiny residual means this is not exact affine aliasing.
    basis=rng.uniform(-.7,.7,(8,2))
    decs=(np.array([[1.,.5,-.4],[.2,-.8,1.]]),np.array([[-.3,1.,.7],[.8,.4,-.9]]))
    gs=[]
    for i,dec in enumerate(decs):
        w=basis@dec
        if full_rank:w=rng.normal(size=w.shape)
        elif i:w[-1,-1]+=perturbation
        gs.append(Gene(schema,pin,fs,rng.uniform(-.2,.2,8),np.ones(8),w))
    bank={g.id:g for g in gs};charts=[];imports=[]
    for i,g in enumerate(gs):
        c=Chart(schema,pin,(g.id,),np.ones(1),rng.uniform(-.2,.2,3),.005,1.,(),"import")
        charts.append(c);source=digest(["module fixture",i,seed])
        imports.append(dict(chart=c.id,source=source,source_parent=None if i==0 else imports[-1]["source"],
                            source_receipt=None if i==0 else digest(["module fixture receipt",seed,i])))
    b=SemanticGenome(schema,pin,bank,charts,imports,routing=False)
    return HomeostaticGenome.from_genome(b,hot_index=False,consolidate=True,extended=False)


def fixture_world(m,seed,world,n=64,*,target=0):
    rng=np.random.default_rng(seed);anchors={};bindings=[]
    for i in range(n):
        names=tuple(f"{world}:{i}:{j}" for j in range(len(m.schema.roles)))
        anchors.update(zip(names,rng.normal(size=(len(names),16))))
        bindings.append(RoleBinding(f"{world}:e{i}",world,m.schema.roles,names))
    s=AnchorStore(world,anchors);c=m.charts[target];keys,fs,cols=m._plan((c.id,))
    q=np.asarray([pair_codes(m.schema,s,b,m.schema.indices(cols)) for b in bindings])
    x=design(q,cols,fs,m.schema.step);pos={f:i for i,f in enumerate(fs)}
    y=c.predict({k:m.genes[k].contribute(x[:,[pos[f] for f in m.genes[k].features]]) for k in keys})
    y+=rng.normal(0,.01,y.shape)
    return s,tuple(bindings),{b.event:tuple(v) for b,v in zip(bindings,y)}


def execution_run(seed):
    base=fixture(seed);m=ModularGenome.from_homeostasis(base,transfer=False)
    p=module_proof(m.genes,tuple(sorted(m.genes)));assert p is not None and len(p.keys)==2 and p.basis.shape[1]==2
    assert not base.proofs
    neg=fixture(seed+1,full_rank=True)
    assert module_proof(neg.genes,tuple(sorted(neg.genes))) is None
    raw=base.checkpoint()
    ref=restore_homeostasis(raw[0],expected_digest=raw[1],role_snapshot=base.pin)
    blob,h=m.checkpoint();replica=restore(blob,expected_digest=h,role_snapshot=m.pin)
    recs=[];restores=0;worst=0.;snap={}
    for i in range(48):
        s,b,y=fixture_world(m,seed*100+i,f"module:{seed}:{i}",target=i//12%2)
        t=m.issue(s,b);r=ref.issue(s,b);z=replica.issue(s,b)
        assert t.residents==r.residents==z.residents and t.issued==r.issued==z.issued
        assert t.pair_products==r.pair_products and np.array_equal(t.probe_codes,r.probe_codes)
        assert all(np.array_equal(a,b) for a,b in zip(t.predictions,z.predictions))
        for a,b0 in zip(t.predictions,r.predictions):
            worst=max(worst,float(np.max(np.abs(a-b0))))
            np.testing.assert_allclose(a,b0,atol=5e-5,rtol=0.)
        a=m.observe(t,y);q=ref.observe(r,y);zz=replica.observe(z,y);assert a==zz
        recs.append(dict(module=a,raw=q))
        if a["module_transition"]=="certified":snap["certified"]=m.checkpoint()[0]
        if i%4==3:
            blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h)
            replica=restore(blob,expected_digest=h,role_snapshot=m.pin);restores+=1
    assert p.id in m.module_state and len(m.module_state[p.id]["worlds"])==VERIFY_WORLDS
    assert not m.module_state[p.id]["revoked"]
    assert tuple(c.id for c in m.charts)==tuple(c.id for c in ref.charts)
    works=[r["module"]["module_work"] for r in recs]
    snap["final"]=m.checkpoint()[0]
    return dict(seed=seed,worlds=len(recs),events=len(recs)*64,rank=p.basis.shape[1],features=len(p.features),
                full_rank_rejected=True,raw_macs=sum(w["raw_reference_macs"] for w in works),
                actual_macs=sum(w["raw_macs"]+w["factored_macs"] for w in works),
                raw_audit_macs=sum(w["raw_macs"] for w in works),factor_macs=sum(w["factored_macs"] for w in works),
                audit_worlds=sum(w["audit"] for w in works),modular_worlds=sum(w["modular_issued"] for w in works),
                max_prediction_difference=worst,bounds=p.bounds,restores=restores,
                raw_mse=float(np.mean([r["raw"]["issued_loss"] for r in recs])),
                module_mse=float(np.mean([r["module"]["issued_loss"] for r in recs])),records=recs),snap


def measure(c,genes,rows):
    fs=chart_features(c,genes)
    x,y,w=partition(rows,fs,c.schema.step);pos={f:i for i,f in enumerate(fs)}
    pred=c.predict({k:genes[k].contribute(x[:,[pos[f] for f in genes[k].features]]) for k in c.genes})
    return _loss(y,pred,w)


def paired_transfer(g,base):
    rows=[];fs=tuple(sorted({f for v in base.genes.values() for f in v.features}));cols=primitives(fs)
    for law in (*TRANSFORMS,"D","noise","G"):
        rr=[]
        for _ in range(BLOCK+5):
            s,b,y=transformed(g,law,PROBE_ROWS)
            q=np.asarray([pair_codes(g.schema,s,e,g.schema.indices(cols)) for e in b])
            rr.append(Evidence(s.world,s.digest,tuple(e.event for e in b),cols,_frozen_codes(q),
                               _frozen(np.asarray([y[e.event] for e in b]))))
        tr,sv,ca,hold=rr[:FIT],rr[FIT:FIT+SELECT],rr[FIT+SELECT:BLOCK],rr[BLOCK:]
        c,sel=fit_recombination(base.genes,base.charts,tr,sv,g.schema,g.pin)
        flat,fsel=fit_flat(g.schema,g.pin,fs,tr,sv,parent=base.active)
        _,_,a,gene,asel,detail=fit_abstraction(base.genes,base.charts,tr,sv,g.schema,g.pin)
        def flat_loss(part):
            x,y,w=partition(part,flat.features,g.schema.step);return _loss(y,flat.predict_design(x),w)
        cc={gene.id:gene}
        target=np.mean(np.vstack([r.future for r in tr]),axis=0)
        def null(part):return float(np.mean([(r.future-target).__pow__(2).mean() for r in part]))
        cs=measure(c,base.genes,ca);fc=flat_loss(ca);ac=measure(a,cc,ca);n=null(ca)
        old=min(measure(o,base.genes,ca) for o in base.charts)
        # Reproduce core proposal selection independently, held-out rows
        # are NEVER used to choose or certify.
        chosen=asel<sel-.005*detail["selection_null"] and asel<=fsel+.03*detail["selection_null"]
        accepted=chosen and ac<=fc+.03*n and ac<.9*min(old,n) and all(measure(a,cc,[r])<.9*null([r]) for r in ca)
        rows.append(dict(law=law,fit_worlds=[r.world for r in tr],select_worlds=[r.world for r in sv],
                         cal_worlds=[r.world for r in ca],holdout_worlds=[r.world for r in hold],
                         chosen=chosen,certified=accepted,baseline_selection=sel,flat_selection=fsel,abstraction_selection=asel,
                         baseline_cal=cs,flat_cal=fc,abstraction_cal=ac,null_cal=n,
                         baseline_holdout=measure(c,base.genes,hold),flat_holdout=flat_loss(hold),
                         abstraction_holdout=measure(a,cc,hold),null_holdout=null(hold),
                         decoder_coefficients=detail["coefficients"],flat_coefficients=flat.weights.size+len(flat.target),
                         selected_atoms=len(detail["atoms"])))
    return rows


def summary(recs,key):
    rs=[r[key] for r in recs]
    return dict(worlds=len(rs),mse=float(np.mean([r["issued_loss"] for r in rs])),
                coverage=sum(r["issued"] is not None for r in rs),births=sum(bool(r["proposal"] and r["proposal"]["accepted"]) for r in rs),
                abstraction_births=sum(r.get("abstraction_birth",False) for r in rs),
                pair_products=sum(r["pair_products"] for r in rs),probe_rows=sum(r["probe_rows"] for r in rs),
                gene_rows=sum(r["gene_rows"] for r in rs))


def transfer_run(seed):
    g=Generator(seed);source=g.warm()
    basic=SemanticGenome.from_morphogenesis(source,routing=False)
    home=HomeostaticGenome.from_genome(basic,hot_index=True,hot_limit=5,policy="persistence",consolidate=True)
    m=ModularGenome.from_homeostasis(home,execution=True,transfer=True)
    blob,h=home.checkpoint();ref=restore_homeostasis(blob,expected_digest=h,role_snapshot=g.pin)
    # Inherited flat gets the same old geometry and observed rows by its
    # policy; it cannot dense-mutate. Separate paired block holds rows exact.
    f=HomeostaticGenome.from_genome(SemanticGenome.from_morphogenesis(source,routing=False,mode="inherited_flat"),
                                  hot_index=True,hot_limit=5,policy="persistence",consolidate=False)
    paired=paired_transfer(g,basic)
    blob,h=m.checkpoint();replica=restore(blob,expected_digest=h,role_snapshot=g.pin)
    records=[];restores=0;buffer_restores=0;checkpoints={}
    phases=[(law,18,"transfer") for law in TRANSFORMS]+[("A",6,"return"),("BX",6,"return"),
               ("C",6,"return"),("AX",6,"return"),("noise",18,"negative"),("G",24,"unseen_geometry"),("A",6,"return")]
    for phase,n,kind in phases:
        for i in range(n):
            s,b,y=transformed(g,phase)
            t=m.issue(s,b);z=replica.issue(s,b)
            assert t.issued==z.issued and t.residents==z.residents and np.array_equal(t.probe_codes,z.probe_codes)
            assert all(np.array_equal(a,v) for a,v in zip(t.predictions+t.probe_predictions,z.predictions+z.probe_predictions))
            a=m.observe(t,y);zz=replica.observe(z,y);assert a==zz
            r=ref.observe(ref.issue(s,b),y);q=f.observe(f.issue(s,b),y)
            records.append(dict(law=phase,phase=kind,index=i,modular=a,homeostasis=r,flat=q))
            if a["abstraction_birth"] and "birth" not in checkpoints:checkpoints["birth"]=m.checkpoint()[0]
            if len(records)%6==0:
                blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h)
                replica=restore(blob,expected_digest=h,role_snapshot=m.pin);restores+=1;buffer_restores+=bool(m.buffer)
                if m.buffer and "buffer" not in checkpoints:checkpoints["buffer"]=blob
    assert tuple(c.id for c in m.charts[:3])==tuple(c.id for c in basic.charts)
    checkpoints["final"]=m.checkpoint()[0]
    metrics={k:summary(records,k) for k in ("modular","homeostasis","flat")}
    sections={j:{k:summary([r for r in records if r["phase"]==j],k) for k in metrics}
              for j in sorted({r["phase"] for r in records})}
    return dict(seed=seed,worlds=len(records),events=80*len(records),initial_genes=len(basic.genes),
                initial_atoms=len(atom_bank(basic.genes)),archive={k:len(v.charts) for k,v in (("modular",m),("homeostasis",ref),("flat",f))},
                genes={k:len(v.genes) for k,v in (("modular",m),("homeostasis",ref),("flat",f))},
                restores=restores,buffer_restores=buffer_restores,paired=paired,summary=metrics,sections=sections,records=records),checkpoints


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir")
    p.add_argument("--pilot",action="store_true");p.add_argument("--section",choices=("all","execution","transfer"),default="all");a=p.parse_args()
    execution=[];transfer=[]
    def add(result,kind,seed):
        data,cp=result;print(kind,seed,json.dumps({k:v for k,v in data.items() if k!="records"},indent=2),flush=True)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(exist_ok=True,parents=True)
            for k,v in cp.items():(d/f"{kind}-{seed}-{k}.json").write_bytes(v)
        return data
    for s in (() if a.section=="transfer" else ((1709,) if a.pilot else (1753,1759))):execution.append(add(execution_run(s),"execution",s))
    for s in (() if a.section=="execution" else ((1711,) if a.pilot else SEEDS)):transfer.append(add(transfer_run(s),"transfer",s))
    Path(a.out).write_text(json.dumps(dict(schema="rfc17-modularity-v1",execution=execution,transfer=transfer),indent=2,allow_nan=False))
    if not a.pilot:
        assert all(t["actual_macs"]<t["raw_macs"] and t["modular_worlds"]>30 and t["max_prediction_difference"]<5e-5 for t in execution)
        assert all(t["summary"]["modular"]["abstraction_births"]>0 and t["restores"]>0 for t in transfer)
        assert all(not t["sections"]["negative"]["modular"]["births"] and not any(r["certified"] for r in t["paired"] if r["law"] in ("noise","G")) for t in transfer)

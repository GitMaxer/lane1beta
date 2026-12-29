"""RFC16 matched counterfactual policy, capacity stress and alias control.

No true phase tags or cue correctness reach the learners. Arbitration
comparison uses exactly the SAME evaluated resident forecasts and receipts.
Capacity stress uses actual RFC14 -> RFC15 genes, not pre-seeded chart laws.
"""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from genome_audit import Generator,PHASES
from semantic_genome import SemanticGenome,restore as restore_genome,chart_features,design,pair_codes,Gene,Chart,digest
from semantic_atlas import PairSchema,AnchorStore,RoleBinding
from genome_homeostasis import HomeostaticGenome,restore,chart_signature,aliases,ALIAS_TOL,VERIFY_WORLDS

SEEDS=(1531,1543,1553)


def clone(base):
    blob,h=base.checkpoint()
    return restore_genome(blob,expected_digest=h,role_snapshot=base.pin,archive_limits=base.archive_limits)


def learned_archive(g):
    source=g.warm();base=SemanticGenome.from_morphogenesis(source)
    for law,n in PHASES:
        for _ in range(n):
            s,b,y,cue,_=g.world(law);base.observe(base.issue(s,b,cue),y)
    assert len(base.charts)==7 and not base.buffer
    return base


def metrics(rows,k):
    rs=[r[k] for r in rows]
    return dict(worlds=len(rs),mse=float(np.mean([r["issued_loss"] for r in rs])),
                covered=sum(r["issued"] is not None for r in rs),pair_products=sum(r["pair_products"] for r in rs),
                motif_products=sum(r["motif_products"] for r in rs),gene_rows=sum(r["gene_rows"] for r in rs),
                probe_rows=sum(r["probe_rows"] for r in rs),
                paired_regret=sum(r.get("paired_regret") or 0. for r in rs),
                cue_issued=sum(r.get("arbitration")=="cue" for r in rs),
                compared=sum(r.get("net_credit") is not None for r in rs))


def run_policy(seed):
    g=Generator(seed);base=learned_archive(g)
    m=HomeostaticGenome.from_genome(base,hot_index=False,consolidate=False,extended=False)
    raw=clone(base)
    persistence=HomeostaticGenome.from_genome(base,policy="persistence",hot_index=False,consolidate=False,extended=False)
    blob,h=m.checkpoint();replica=restore(blob,expected_digest=h,role_snapshot=g.pin)
    records=[];restores=0;archive=tuple(c.id for c in base.charts);checkpoints={}
    # Stable -> rapid -> deceptive stable -> rapid. Learner sees only
    # prefix observations, not the timescale or whether cues are corrupt.
    schedule=(("stable",["A"]*12+["D"]*12+["B"]*12+["E"]*12,.18,.10),
              ("rapid",list(g.rng.permutation(list(g.mix)*10)),.25,.10),
              ("deceptive",["F"]*12+["C"]*12+["G"]*12,.60,.10),
              ("rapid_return",list(g.rng.permutation(list(g.mix)*5)),.20,.10))
    for phase,laws,corrupt,missing in schedule:
        for law in laws:
            s,b,y,cue,hint=g.world(str(law),corrupt=corrupt,missing=missing)
            t=m.issue(s,b,cue);r=raw.issue(s,b,cue);p=persistence.issue(s,b,cue);z=replica.issue(s,b,cue)
            # Same pair order, computations, prefix probes, and predictions.
            assert t.residents==r.residents==p.residents==z.residents
            assert t.pair_products==r.pair_products==p.pair_products==z.pair_products
            assert np.array_equal(t.probe_codes,r.probe_codes) and np.array_equal(t.probe_codes,p.probe_codes)
            for x1,x2,x3,x4 in zip(t.predictions+t.probe_predictions,r.predictions+r.probe_predictions,
                                   p.predictions+p.probe_predictions,z.predictions+z.probe_predictions):
                assert np.array_equal(x1,x2) and np.array_equal(x1,x3) and np.array_equal(x1,x4)
            assert t.issued==z.issued
            a=m.observe(t,y);q=raw.observe(r,y);c=persistence.observe(p,y);d=replica.observe(z,y)
            assert a==d and a["losses"]==q["losses"]==c["losses"] and m.active==raw.active==persistence.active
            # Evaluator-only matched regret for RFC15 (no feedback to it).
            if a["cue_loss"] is not None:
                q["paired_regret"]=q["issued_loss"]-min(a["cue_loss"],a["continuity_loss"])
                q["net_credit"]=a["net_credit"];q["arbitration"]="cue" if q["issued"]==a["cue_candidate"] else "persistence"
            records.append(dict(phase=phase,law=str(law),hint=hint,adaptive=a,raw=q,persistence=c))
            if len(records)%3==0:
                blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h)
                replica=restore(blob,expected_digest=h,role_snapshot=g.pin);restores+=1
                if m.comparisons and "credit" not in checkpoints:checkpoints["credit"]=blob
    assert tuple(c.id for c in m.charts)==archive==tuple(c.id for c in raw.charts)==tuple(c.id for c in persistence.charts)
    blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h);checkpoints["final"]=blob
    keys=("adaptive","raw","persistence")
    result=dict(seed=seed,archive=len(archive),worlds=len(records),events=80*len(records),matched=True,
                exact_restores=restores,comparisons=m.comparisons,checkpoint_bytes=len(blob),
                summary={k:metrics(records,k) for k in keys},
                phase={p:{k:metrics([r for r in records if r["phase"]==p],k) for k in keys} for p,*_ in schedule},
                hint={h:{k:metrics([r for r in records if r["hint"]==h],k) for k in keys}
                      for h in sorted({r["hint"] for r in records})},records=records)
    return result,checkpoints


def capacity_run(seed):
    g=Generator(seed);source=g.warm();base=SemanticGenome.from_morphogenesis(source,routing=False)
    m=HomeostaticGenome.from_genome(base,policy="persistence",hot_limit=5,consolidate=True)
    ref=clone(base);roots=tuple(c.id for c in m.charts)
    # Capacity-matched plain RFC15 scheduling: isolate the hot-index
    # tradeoff separately from simply making more archive slots available.
    sb,sh=base.checkpoint()
    expanded=restore_genome(sb,expected_digest=sh,role_snapshot=base.pin,archive_limits=m.archive_limits)
    # Distinct signed mixtures of the three learned genes; no chart labels,
    # gains, known module boundaries, or correct answer supplied to learner.
    combos=[t for t in product((-1,0,1),repeat=3) if t not in ((0,0,0),(1,0,0),(0,1,0),(0,0,1))]
    chosen=[combos[i] for i in g.rng.permutation(len(combos))[:18]]
    for i,t in enumerate(chosen):g.mix[f"X{i:02}"]={k:float(v) for k,v in zip("ABC",t) if v}
    phases=[(f"X{i:02}",11) for i in range(len(chosen))]+[(k,5) for k in ("A","B","C","X00","X01","X02")]
    records=[];restores=nonempty=0;checkpoints={}
    blob,h=m.checkpoint();replica=restore(blob,expected_digest=h,role_snapshot=g.pin)
    for law,n in phases:
        for j in range(n):
            s,b,y,_,_=g.world(law,cue=False)
            t=m.issue(s,b);z=replica.issue(s,b)
            assert t.residents==z.residents and t.issued==z.issued and np.array_equal(t.probe_codes,z.probe_codes)
            assert all(np.array_equal(a,b) for a,b in zip(t.predictions+t.probe_predictions,z.predictions+z.probe_predictions))
            a=m.observe(t,y);c=replica.observe(z,y);assert a==c
            r=ref.observe(ref.issue(s,b),y)
            e=expanded.observe(expanded.issue(s,b),y)
            assert len(m.hot)<=m.hot_limit and len(t.residents)<=2
            records.append(dict(law=law,index=j,homeostasis=a,rfc15=r,expanded=e))
            if len(records)%5==0:
                blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h)
                replica=restore(blob,expected_digest=h,role_snapshot=g.pin);restores+=1;nonempty+=bool(m.buffer)
                if m.buffer and "pending" not in checkpoints:checkpoints["pending"]=blob
    blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h);checkpoints["final"]=blob
    assert tuple(c.id for c in m.charts[:3])==roots
    # Read all old and new functions on independent worlds. Retrospective
    # oracle is deliberately NOT presented as issued online prediction.
    oracle={}
    for law in ("A","B","C",*(f"X{i:02}" for i in range(len(chosen)))):
        s,b,y,_,_=g.world(law,n=80,cue=False);cols=tuple(range(g.schema.count))
        q=np.asarray([g.schema.encode(s,e) for e in b]);x=design(q,cols,m.features,g.schema.step)
        pos={f:i for i,f in enumerate(m.features)}
        gs={k:gene.contribute(x[:,[pos[f] for f in gene.features]]) for k,gene in m.genes.items()}
        actual=np.asarray([y[e.event] for e in b])
        oracle[law]=min(float(np.mean((c.predict(gs)-actual)**2)) for c in m.charts)
    births=[json.loads(r) for r in m.receipts]
    result=dict(seed=seed,truth_mixtures=chosen,worlds=len(records),events=len(records)*80,archive=len(m.charts),
                reference_archive=len(ref.charts),expanded_archive=len(expanded.charts),genes=len(m.genes),hot=len(m.hot),hot_limit=m.hot_limit,
                classes=len(set(m.classes.values())),births=len(births),recombined=sum(r["kind"]=="recombine" for r in births),
                evictions=sum(len(r["homeostasis"]["hot_evicted"]) for r in records),
                promotions=sum(len(r["homeostasis"]["hot_promoted"]) for r in records),
                cold_revivals=sum(r["homeostasis"]["cold_full_revival"] for r in records),
                old_root_recall=sum(r["homeostasis"]["recall"] in roots for r in records),
                restores=restores,nonempty_restores=nonempty,checkpoint_bytes=len(blob),
                best_archive_oracle=oracle,summary={k:metrics(records,k) for k in ("homeostasis","rfc15","expanded")},records=records)
    return result,checkpoints


def alias_fixture():
    schema=PairSchema(("a","b","c","d"),.01);pin="rfc16-affine-controlled-fixture"
    features=((0,),(1,))
    B=np.array([[1.,.5],[-.25,1.]])
    g0=Gene(schema,pin,features,np.array([.125,-.25]),np.ones(2),B)
    # g1(x)=2*g0(x)+shift exactly over real binary-rational parameters.
    g1=Gene(schema,pin,features,np.array([-.125,.25]),np.full(2,2.),4*B)
    # Distinct slope, close enough to expose unsafe tolerance-only merging.
    near=Gene(schema,pin,features,np.array([.125,-.25]),np.ones(2),B+np.array([[2**-19,0.],[0.,0.]]))
    bank={g.id:g for g in (g0,g1,near)}
    shift=-(g1.center@(2*B))+2*(g0.center@B)
    bias=np.array([.25,-.125])
    specs=((g0,1.,bias),(g1,.5,bias-.5*shift),(near,1.,bias))
    charts=[];imports=[]
    for i,(gene,gain,offset) in enumerate(specs):
        c=Chart(schema,pin,(gene.id,),np.array([gain]),offset,1e-8,1.,(),"import")
        charts.append(c);source=digest(["control source",i])
        imports.append(dict(chart=c.id,source=source,source_parent=None if i==0 else imports[-1]["source"],
                            source_receipt=None if i==0 else digest(["control receipt",i])))
    m=SemanticGenome(schema,pin,bank,charts,imports,routing=False)
    return m,charts[0].id,charts[1].id,g1.id,near.id


def alias_world(base,world,seed,n=48):
    rng=np.random.default_rng(seed);anchors={};bindings=[]
    for j in range(n):
        names=tuple(f"{world}:{j}:{k}" for k in range(4));anchors.update(zip(names,rng.normal(size=(4,16))))
        bindings.append(RoleBinding(f"{world}:e{j}",world,base.schema.roles,names))
    s=AnchorStore(world,anchors);_,features,cols=base._plan((base.charts[0].id,))
    q=np.asarray([base.schema.encode(s,b) for b in bindings]);x=design(q,tuple(range(base.schema.count)),features,base.schema.step)
    c=base.charts[0];g=base.genes[c.genes[0]];p=c.predict({g.id:g.contribute(x)})
    return s,tuple(bindings),{b.event:tuple(y) for b,y in zip(bindings,p)}


def alias_control():
    base,a,b,k,near=alias_fixture()
    m=HomeostaticGenome.from_genome(base,hot_index=False,consolidate=True,extended=False)
    assert m.classes[a]==m.classes[b] and len(set(m.classes.values()))==2
    assert k in m.proofs and near not in m.proofs
    ref=clone(base);records=[];max_difference=0.;restores=0
    for i in range(24):
        s,bs,y=alias_world(base,f"alias{i}",1601+i)
        t=m.issue(s,bs);r=ref.issue(s,bs)
        # Compare actual chosen chart predictions to raw functions on SAME
        # geometry, irrespective of differing incumbent tie breaks.
        q=np.asarray([m.schema.encode(s,e) for e in bs])
        for chart_id,p in zip(t.residents,t.predictions):
            c=m.by_id[chart_id];features=chart_features(c,m.genes)
            x=design(q,tuple(range(m.schema.count)),features,m.schema.step)
            pos={f:j for j,f in enumerate(features)}
            true=c.predict({key:m.genes[key].contribute(x[:,[pos[f] for f in m.genes[key].features]]) for key in c.genes})
            max_difference=max(max_difference,float(np.max(np.abs(p-true))))
            np.testing.assert_allclose(p,true,rtol=0,atol=ALIAS_TOL)
        rec=m.observe(t,y);ref.observe(r,y);records.append(rec)
        if i%4==0:
            blob,h=m.checkpoint();m=restore(blob,expected_digest=h,role_snapshot=m.pin);restores+=1
    assert len(m.alias_state[k]["worlds"])==VERIFY_WORLDS and not m.alias_state[k]["revoked"]
    assert near not in m.alias_state
    # Fixed matched pair, no learning/selection: verify execution counters.
    s,bs,y=alias_world(base,"kernel",1709,n=256);keys,features,cols=m._plan((a,b))
    q=np.asarray([pair_codes(m.schema,s,e,m.schema.indices(cols)) for e in bs])
    assert m.home_cursor%16!=0  # actual 24-world verification trace
    m._alias_stats={"evaluated":0,"reconstructed":0};m._alias_checks={}
    pred,_=m._contributions(q,cols,keys,features)
    raw,_=base._contributions(q,cols,keys,features)
    for key in keys:np.testing.assert_allclose(pred[key],raw[key],rtol=0,atol=ALIAS_TOL)
    assert m._alias_stats["evaluated"]==len(bs) and m._alias_stats["reconstructed"]==len(bs)
    return dict(charts=len(m.charts),functional_classes=len(set(m.classes.values())),
                candidate_aliases=len(m.proofs),verified_aliases=1,near_alias_rejected=True,
                verified_worlds=m.alias_state[k]["worlds"],verification_errors=m.alias_state[k]["errors"],
                analytic_envelope=m.proofs[k].bound,max_chart_difference=max_difference,
                restores=restores,matched_kernel_events=len(bs),raw_gene_rows=len(bs)*len(keys),
                consolidated_gene_rows=m._alias_stats["evaluated"],reconstructed_rows=m._alias_stats["reconstructed"],
                records=records)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir");p.add_argument("--pilot",action="store_true");p.add_argument("--section",choices=("all","policy","capacity"),default="all");a=p.parse_args()
    trials=[];caps=[]
    for seed in (() if a.section=="capacity" else ((1511,) if a.pilot else SEEDS)):
        t,c=run_policy(seed);trials.append(t)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(parents=True,exist_ok=True)
            for k,v in c.items():(d/f"policy-{seed}-{k}.json").write_bytes(v)
        print("policy",seed,json.dumps({k:v for k,v in t.items() if k!="records"},indent=2),flush=True)
    for seed in (() if a.section=="policy" else ((1513,) if a.pilot else (1597,1601))):
        t,c=capacity_run(seed);caps.append(t)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(parents=True,exist_ok=True)
            for k,v in c.items():(d/f"capacity-{seed}-{k}.json").write_bytes(v)
        print("capacity",seed,json.dumps({k:v for k,v in t.items() if k!="records"},indent=2),flush=True)
    alias=alias_control()
    print("alias",json.dumps({k:v for k,v in alias.items() if k!="records"},indent=2),flush=True)
    Path(a.out).write_text(json.dumps(dict(schema="rfc16-homeostasis-v1",policy=trials,capacity=caps,alias=alias),indent=2,allow_nan=False))
    if not a.pilot:
        assert all(t["matched"] and t["comparisons"]>0 and t["exact_restores"]>0 for t in trials)
        assert all(t["archive"]>16 and t["reference_archive"]==16 and t["hot"]<=t["hot_limit"]
                   and t["expanded_archive"]>16 and t["cold_revivals"]>0 and t["nonempty_restores"]>0 and max(t["best_archive_oracle"].values())<.05 for t in caps)

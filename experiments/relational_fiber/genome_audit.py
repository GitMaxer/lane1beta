"""RFC15: continuous hidden composition and archive recall, paired controls.

The learner receives supplied anonymous role bindings and noisy/missing
prefix cues. No phase labels, module boundaries, coefficient truth or future
observations reach issue. Source wiring is learned by actual RFC14.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_atlas import AnchorStore, RoleBinding, PairSchema, observation, fit_atlas, _json
from morphogenesis import Morphogenesis, Wiring, restore as restore_morph, pair_codes, primitives, design
from semantic_genome import (SemanticGenome, restore, ContextIndex, chart_features, PROBE_ROWS,
                             FIT, SELECT, CAL, BLOCK, fit_flat, fit_recombination, partition,
                             Gene, Chart, split_wiring, _loss, digest)

SEEDS=(1423,1429,1451)
PHASES=(("A",7),("B",7),("C",7),("D",14),("A",7),("E",14),("B",7),
        ("F",14),("D",7),("G",23),("C",7),("E",7),("A",7),("F",7),("G",7))
# Context signals deliberately probabilistic (not IDs), some overlapping.
CUES={"A":(-.8,-.8),"B":(-.8,.4),"C":(.4,-.8),"D":(.0,.0),
      "E":(.8,-.4),"F":(-.4,.8),"G":(.8,.8)}


class Generator:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed);self.cue_rng=np.random.default_rng(seed+100000)
        self.schema=PairSchema(tuple(f"slot:{i:02}" for i in range(12)),.002)
        self.pin=f"rfc15-role-pin:{seed}";self.count=0
        self.pair_ix=np.asarray(self.schema.pairs)
        ix={tuple(p):i for i,p in enumerate(self.schema.pairs)}
        def p(a,b):return ix[tuple(sorted((int(a),int(b))))]
        # Randomize role numbering; true gene boundaries never exposed.
        a,b,c=np.split(self.rng.permutation(12),3)
        def local(v,kind):
            e=p(v[0],v[1]);f=p(v[0],v[2]);g=p(v[0],v[3]);h=p(v[1],v[2])
            if kind==0:return ((e,),(f,),(g,),(h,))
            if kind==1:return ((e,),(f,),tuple(sorted((e,g))),(h,))
            return ((g,),tuple(sorted((e,f))),tuple(sorted((e,f,h))),(h,))
        self.modules={"A":local(a,0),"B":local(b,1),"C":local(c,2)}
        # Connected, genuinely new cross-module pair/motif support.
        j=p(a[0],b[0]);k=p(a[0],c[0]);l=p(b[1],c[1])
        self.modules["G"]=((j,),(l,),tuple(sorted((j,k))))
        base=np.array([[.9,.45],[-.65,.85],[.8,-.55],[-.55,-.75]])
        self.weights={k:base[self.rng.permutation(4)]*self.rng.choice([-1.,1.],size=(4,1)) for k in ("A","B","C")}
        self.weights["G"]=np.array([[.9,.5],[-.8,.7],[.6,-.9]])
        self.mix={"A":{"A":1.},"B":{"B":1.},"C":{"C":1.},
                  "D":{"A":.90,"B":-.95},"E":{"B":.95,"C":-.90},
                  "F":{"A":-.92,"C":.95},"G":{"G":1.}}
        self.amp=.7/11
        self.rot=np.linalg.qr(self.rng.normal(size=(12,12)))[0]

    def truth(self,law):
        return tuple(sorted({f for m in self.mix[law] for f in self.modules[m]}))

    def world(self,law,n=80,*,cue=True,corrupt=.16,missing=.10):
        w=f"w{self.count:05}";self.count+=1
        anchors={};bindings=[];actual={}
        for j in range(n):
            signs=self.rng.choice([-1.,1.],self.schema.count)
            gram=np.eye(12);a,b=self.pair_ix.T;gram[a,b]=gram[b,a]=self.amp*signs
            vec=np.linalg.cholesky(gram)@self.rot;names=tuple(f"{w}:{j}:{k}" for k in range(12))
            anchors.update(zip(names,vec))
            binding=RoleBinding(f"{w}:e{j}",w,self.schema.roles,names);bindings.append(binding)
            if law=="noise":y=self.rng.normal(0,1.3,2)
            else:
                y=sum(gain*np.asarray([np.prod(signs[list(f)]) for f in self.modules[m]])@self.weights[m]
                      for m,gain in self.mix[law].items())+self.rng.normal(0,.075,2)
            actual[binding.event]=tuple(float(t) for t in y)
        hint=None;hint_kind="missing"
        if cue and self.cue_rng.random()>=missing:
            name=law if law in CUES else "A";hint_kind="nominal"
            if self.cue_rng.random()<corrupt:
                name=self.cue_rng.choice([k for k in CUES if k!=name]);hint_kind="corrupt"
            hint=tuple(np.clip(np.asarray(CUES[name])+self.cue_rng.normal(0,.09,2),-1.,1.))
        return AnchorStore(w,anchors),tuple(bindings),actual,hint,hint_kind

    def warm(self):
        def partition(n):
            rows=[]
            for _ in range(n):
                s,b,y,_,_=self.world("A",cue=False)
                rows.extend(observation(self.schema,s,e,y[e.event]) for e in b)
            return rows
        tr,sv,ca=partition(12),partition(6),partition(6)
        model=fit_atlas(self.schema,self.pin,tr,sv,ca,max_facets=8,reg=.01).model
        assert model.promoted and tuple(sorted((f,) for f in model.facets))==self.truth("A")
        source=Morphogenesis(Wiring.from_atlas(model))
        for law in ("B","C"):
            for _ in range(15):
                s,b,y,_,_=self.world(law,cue=False);source.observe(source.issue(s,b),y)
        assert len(source.models)==3,[(m.features,m.cal_loss) for m in source.models]
        assert [m.features for m in source.models]==[self.truth(k) for k in ("A","B","C")]
        return source


def summary(records,branch):
    rs=[r[branch] for r in records]
    return dict(worlds=len(rs),mse=float(np.mean([r["issued_loss"] for r in rs])),
                covered=sum(r["issued"] is not None for r in rs),pair_products=sum(r["pair_products"] for r in rs),
                motif_products=sum(r.get("motif_products",0) for r in rs),
                gene_rows=sum(r.get("gene_rows",0) for r in rs),
                probe_rows=sum(r.get("probe_rows",0) for r in rs),
                retirements=sum(len(r.get("retired",())) for r in rs),revivals=sum(len(r.get("revived",())) for r in rs),
                recalls=sum(r.get("recall") is not None for r in rs),routed=sum(r.get("routed",False) for r in rs))


def run(seed):
    g=Generator(seed);source=g.warm()
    m=SemanticGenome.from_morphogenesis(source)
    flat=SemanticGenome.from_morphogenesis(source,mode="inherited_flat")
    dense=SemanticGenome.from_morphogenesis(source,mode="dense_flat")
    nohint=SemanticGenome.from_morphogenesis(source,routing=False)
    sb,sh=source.checkpoint();rfc14=restore_morph(sb,expected_digest=sh,role_snapshot=g.pin)
    blob,h=m.checkpoint();replica=restore(blob,expected_digest=h,role_snapshot=g.pin)
    checkpoints={};restores=buffer_restores=0;records=[];root_ids=tuple(c.id for c in m.charts)
    # Verify exact algebraic source readback on unseen geometry (up to
    # floating summation order). No updates/labels used.
    s,b,_,_,_=g.world("A",cue=False)
    q=np.asarray([g.schema.encode(s,e) for e in b])
    for old,c in zip(source.models,m.charts):
        f=chart_features(c,m.genes);x=design(q,tuple(range(g.schema.count)),f,g.schema.step);pos={f:i for i,f in enumerate(f)}
        pred=c.predict({k:m.genes[k].contribute(x[:,[pos[f] for f in m.genes[k].features]]) for k in c.genes})
        oldp=old.predict_design(design(q,tuple(range(g.schema.count)),old.features,g.schema.step))
        np.testing.assert_allclose(pred,oldp,atol=2e-14,rtol=2e-14)
    for law,n in PHASES:
        for i in range(n):
            s,b,y,cue,hint_kind=g.world(law)
            t=m.issue(s,b,cue);r=replica.issue(s,b,cue)
            assert t.issued==r.issued and t.residents==r.residents and np.array_equal(t.probe_codes,r.probe_codes)
            assert all(np.array_equal(a,b) for a,b in zip(t.predictions+t.probe_predictions,r.predictions+r.probe_predictions))
            rec=m.observe(t,y);assert rec==replica.observe(r,y)
            fr=flat.observe(flat.issue(s,b,cue),y);dr=dense.observe(dense.issue(s,b,cue),y)
            nr=nohint.observe(nohint.issue(s,b,cue),y)
            rt=rfc14.issue(s,b);rr=rfc14.observe(rt,y)
            rr["issued_loss"]=rr["nulls"][0] if rr["issued"] is None else rr["losses"][rr["issued"]]
            records.append(dict(law=law,index=i,hint=hint_kind,genome=rec,flat=fr,dense=dr,nohint=nr,rfc14=rr))
            if len(records)%3==0:
                blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h)
                restores+=1;buffer_restores+=bool(m.buffer)
                if m.buffer and "pending" not in checkpoints:checkpoints["pending"]=blob
                replica=restore(blob,expected_digest=h,role_snapshot=g.pin)
    blob,h=m.checkpoint();assert replica.checkpoint()==(blob,h);checkpoints["final"]=blob
    assert tuple(c.id for c in m.charts[:len(root_ids)])==root_ids
    # Post-learning randomized switches: identical archive, separate online
    # context traces; no further births allowed by the known-law experiment.
    routed=restore(blob,expected_digest=h,role_snapshot=g.pin)
    blind=restore(blob,expected_digest=h,role_snapshot=g.pin);blind.routing=False;blind.context=ContextIndex()
    switch=[]
    for law in g.rng.permutation(list(g.mix)*10):
        s,b,y,cue,hint_kind=g.world(str(law),corrupt=.25,missing=.10)
        a=routed.observe(routed.issue(s,b,cue),y);z=blind.observe(blind.issue(s,b,cue),y)
        switch.append(dict(law=str(law),hint=hint_kind,routed=a,blind=z))
    assert tuple(c.id for c in routed.charts)==tuple(c.id for c in m.charts)
    assert tuple(c.id for c in blind.charts)==tuple(c.id for c in m.charts)
    # No stale or transplanted phase information. Score truly fresh known-law
    # readback across *all* charts as retrospective capacity oracle only.
    reentry={}
    for law in g.mix:
        s,b,y,_,_=g.world(law,cue=False);cols=tuple(range(g.schema.count))
        q=np.asarray([g.schema.encode(s,e) for e in b]);x=design(q,cols,m.features,g.schema.step)
        pos={f:i for i,f in enumerate(m.features)}
        gs={k:m.genes[k].contribute(x[:,[pos[f] for f in m.genes[k].features]]) for k in m.genes}
        actual=np.asarray([y[e.event] for e in b])
        reentry[law]=[(c.id,float(np.mean((c.predict(gs)-actual)**2))) for c in m.charts]
    # Noise with misleading cue: same imported archive, no new knowledge.
    noise=SemanticGenome.from_morphogenesis(source)
    neg=[]
    for _ in range(24):
        s,b,y,cue,_=g.world("noise",corrupt=0,missing=0)
        neg.append(noise.observe(noise.issue(s,b,cue),y))
    births=[json.loads(r) for r in m.receipts]
    # Deliberately paired few-shot transfer test independent of online
    # control: same frozen source archive and identical observed data.
    transfer=[]
    base=SemanticGenome.from_morphogenesis(source)
    for law in ("D","E","F"):
        observed=[]
        for _ in range(BLOCK):
            s,b,y,_,_=g.world(law,n=PROBE_ROWS,cue=False)
            q=np.asarray([pair_codes(g.schema,s,e,g.schema.indices(base.cols)) for e in b],dtype=np.int16)
            from morphogenesis import Evidence,_frozen_codes
            from emergent_roles import _frozen
            observed.append(Evidence(s.world,s.digest,tuple(e.event for e in b),base.cols,_frozen_codes(q),
                                     _frozen(np.asarray([y[e.event] for e in b]))))
        base.buffer=observed
        candidate,_,proposal=base._propose("inherited")
        # No promotion needed for this diagnostic. Fit again using only fit
        # and selection worlds (never calibration); frozen diagnostic models.
        tr=observed[:FIT];sv=observed[FIT:FIT+SELECT]
        rc,_=fit_recombination(base.genes,base.charts,tr,sv,g.schema,g.pin)
        fc,_=fit_flat(g.schema,g.pin,base.features,tr,sv,parent=base.active)
        s,b,y,_,_=g.world(law,n=256,cue=False)
        q=np.asarray([g.schema.encode(s,e) for e in b]);cols=tuple(range(g.schema.count))
        xp=design(q,cols,base.features,g.schema.step);pos={f:i for i,f in enumerate(base.features)}
        gs={k:gene.contribute(xp[:,[pos[f] for f in gene.features]]) for k,gene in base.genes.items()}
        actual=np.asarray([y[e.event] for e in b])
        transfer.append(dict(law=law,fit_events=FIT*PROBE_ROWS,select_events=SELECT*PROBE_ROWS,cal_events=CAL*PROBE_ROWS,
                             recombine_mse=float(np.mean((rc.predict(gs)-actual)**2)),
                             flat_mse=float(np.mean((fc.predict_design(design(q,cols,fc.features,g.schema.step))-actual)**2)),
                             recombine_parameters=len(rc.genes)+len(rc.bias),flat_parameters=fc.weights.size+len(fc.target),
                             proposal=proposal,accepted=candidate is not None))
    trial=dict(seed=seed,roles=len(g.schema.roles),pairs=g.schema.count,truth={k:g.truth(k) for k in g.mix},
               source_genes=len(SemanticGenome.from_morphogenesis(source).genes),source_charts=len(source.models),
               summaries={k:summary(records,k) for k in ("genome","flat","dense","nohint","rfc14")},
               phases={law:{k:summary([r for r in records if r["law"]==law],k) for k in ("genome","flat","dense","nohint","rfc14")} for law in g.mix},
               births=births,charts=[dict(id=c.id,kind=c.kind,parents=c.parents,genes=c.genes,features=chart_features(c,m.genes)) for c in m.charts],
               archive=len(m.charts),genes=len(m.genes),exact_restores=restores,nonempty_restores=buffer_restores,checkpoint_bytes=len(blob),
               readback_oracle=reentry,switch={k:summary(switch,k) for k in ("routed","blind")},
               switch_hint={kind:{k:summary([r for r in switch if r["hint"]==kind],k) for k in ("routed","blind")}
                            for kind in sorted({r["hint"] for r in switch})},
               transfer=transfer,noise_births=len(noise.charts)-len(source.models),
               noise_proposals=[r["proposal"] for r in neg if r["proposal"] is not None],records=records,switch_records=switch)
    return trial,checkpoints


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir");p.add_argument("--pilot",action="store_true");a=p.parse_args()
    trials=[]
    for seed in ((1409,) if a.pilot else SEEDS):
        t,c=run(seed);trials.append(t)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(parents=True,exist_ok=True)
            for k,v in c.items():(d/f"{seed}-{k}.json").write_bytes(v)
        print(json.dumps({k:v for k,v in t.items() if k not in ("records","switch_records","readback_oracle","noise_proposals","phases","charts","births","transfer")},indent=2),flush=True)
        print("births",[(r["kind"],r["parents"],r["features"],r["calibration_loss"],r["flat_loss"]) for r in t["births"]],flush=True)
        print("transfer",[(r["law"],r["recombine_mse"],r["flat_mse"],r["accepted"]) for r in t["transfer"]],flush=True)
    if not a.pilot:
        # Fixed acceptance gates: structural recovery and independent fresh
        # readback, not a demanded speed or MSE order between online modes.
        for t in trials:
            assert t["archive"]>=7 and t["exact_restores"]>0 and t["nonempty_restores"]>0
            assert len([r for r in t["births"] if r["kind"]=="recombine" and len(r["parents"])>=2 and not r["new_genes"]])>=3
            assert any(r["kind"]=="mutation" for r in t["births"])
            assert t["noise_births"]==0 and len(t["noise_proposals"])>=2
            assert all(min(v for _,v in values)<.04 for values in t["readback_oracle"].values())
            actual={tuple(tuple(f) for f in c["features"]) for c in t["charts"]}
            assert all(tuple(t["truth"][k]) in actual for k in ("A","B","C","D","E","F"))
            assert all(max(len(r["genome"]["residents"]),len(r["flat"]["residents"]),len(r["dense"]["residents"]))<=2 for r in t["records"])
    Path(a.out).write_text(json.dumps(dict(schema="rfc15-genome-v1",trials=trials),indent=2,allow_nan=False))

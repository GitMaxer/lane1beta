"""Paired causal stream with genuinely changed topology, not weight reversal.
Anonymous supplied roles; generator law never reaches either controller.
A/B disjoint pair law, C pure degree-2/3 motifs, D strict sparse sublaw.
All phase labels are evaluator metadata only.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_atlas import AnchorStore, RoleBinding, PairSchema, observation, fit_atlas
from morphogenesis import Morphogenesis, Wiring, restore, motif_catalog, primitives, GroupBinding, pair_codes
from atlas_adaptation import AtlasPortfolio, CompactAtlasPlasticity

SEEDS=(1301,1327,1361)
PHASES=(("A",10),("B",22),("A",10),("C",24),("B",10),("D",22),("C",10),("A",10))


class Generator:
    def __init__(self,seed,roles=8):
        self.rng=np.random.default_rng(seed)
        self.schema=PairSchema(tuple(f"slot:{i:02}" for i in range(roles)),.002)
        self.pin=f"anonymous-role-schema:{seed}:{roles}"
        self.count=0
        # Hidden law; choose independent pairs and incident/triangle motifs.
        pairs=self.rng.choice(self.schema.count,6,replace=False)
        self.laws={"A":tuple((int(p),) for p in pairs[:3]),
                   "B":tuple((int(p),) for p in pairs[3:])}
        motifs=motif_catalog(self.schema)
        wedges=[f for f in motifs if len(f)==2];triangles=[f for f in motifs if len(f)==3]
        # At 8 roles catalog is complete. Draw distinct high-order
        # dependencies from *all* legal wedges/triangles, independent of fit.
        wedge=wedges[self.rng.integers(len(wedges))]
        tri_options=[f for f in triangles if not set(f)&set(wedge)]
        triangle=tri_options[self.rng.integers(len(tri_options))]
        self.laws["C"]=(wedge,triangle)
        self.laws["D"]=(self.laws["A"][0],)
        self.amp=.7/(roles-1)
        self.pair_ix=np.asarray(self.schema.pairs)
        self.rot=np.linalg.qr(self.rng.normal(size=(roles,roles)))[0]

    def world(self,law,n=80):
        w=f"w{self.count:04}";self.count+=1
        anchors={};bindings=[];actual={}
        for j in range(n):
            # SPD Gram with independent signed off-diagonal entries by
            # strict diagonal dominance. Cholesky realizes actual anchors.
            signs=self.rng.choice([-1.,1.],self.schema.count)
            gram=np.eye(len(self.schema.roles));a,b=self.pair_ix.T
            gram[a,b]=gram[b,a]=self.amp*signs
            vec=np.linalg.cholesky(gram)@self.rot
            names=tuple(f"{w}:{j}:{k}" for k in range(len(vec)))
            anchors.update(zip(names,vec))
            binding=RoleBinding(f"{w}:e{j}",w,self.schema.roles,names)
            bindings.append(binding)
            if law=="noise":
                y=self.rng.normal(size=2)
            else:
                x=np.asarray([np.prod(signs[list(f)]) for f in self.laws[law]])
                coeff={"A":np.array([[.9,.4],[.65,-.8],[-.65,.55]]),
                       "B":np.array([[-.8,.6],[.9,.5],[.6,-.75]]),
                       "C":np.array([[1.1,.65],[-.75,1.05]]),
                       "D":np.array([[-1.2,.9]])}[law]
                y=x@coeff+self.rng.normal(0,.035,2)
            actual[binding.event]=tuple(float(t) for t in y)
        return AnchorStore(w,anchors),tuple(bindings),actual

    def initial(self):
        def partition(n):
            rows=[]
            for _ in range(n):
                s,b,y=self.world("A")
                rows.extend(observation(self.schema,s,e,y[e.event]) for e in b)
            return rows
        tr,sv,ca=partition(12),partition(6),partition(6)
        model=fit_atlas(self.schema,self.pin,tr,sv,ca,max_facets=8,reg=.01).model
        assert model.promoted and set(model.facets)==set(primitives(self.laws["A"])),model.facets
        return model


def mass(r):
    return r["losses"][r["issued"]] if r["issued"] is not None else r["nulls"][0]


def run(seed,roles=8):
    g=Generator(seed,roles);initial=g.initial();w=Wiring.from_atlas(initial)
    adaptive=Morphogenesis(w);fixed=Morphogenesis(w,allow_growth=False)
    original=CompactAtlasPlasticity(AtlasPortfolio(initial))
    linear=Morphogenesis(w,motif_budget=0)
    blob,digest=adaptive.checkpoint();replica=restore(blob,expected_digest=digest,role_snapshot=g.pin)
    records=[];restores=buffer_restores=0;checkpoints={}
    phases=PHASES if roles==8 else (("A",8),("B",22),("A",8),("B",8))
    for phase,count in phases:
        for index in range(count):
            s,b,y=g.world(phase)
            a=adaptive.issue(s,b);r=replica.issue(s,b);f=fixed.issue(s,b);o=original.issue(s,b);l=linear.issue(s,b)
            assert a.active==r.active and a.snapshots==r.snapshots and np.array_equal(a.probe_codes,r.probe_codes)
            assert all(np.array_equal(x,z) for x,z in zip(a.predictions,r.predictions))
            ar=adaptive.observe(a,y);rr=replica.observe(r,y);fr=fixed.observe(f,y);orr=original.observe(o,y);lr=linear.observe(l,y)
            assert ar==rr
            records.append(dict(phase=phase,phase_index=index,adaptive=ar,fixed=fr,rfc13=orr,linear=lr))
            if len(records)%3==0:
                blob,digest=adaptive.checkpoint();assert replica.checkpoint()==(blob,digest)
                restores+=1;buffer_restores+=bool(adaptive.buffer)
                if adaptive.buffer and "pending" not in checkpoints:checkpoints["pending"]=blob
                replica=restore(blob,expected_digest=digest,role_snapshot=g.pin)
    blob,digest=adaptive.checkpoint();assert replica.checkpoint()==(blob,digest)
    checkpoints["final"]=blob
    def aggregate(rs):
        a=[r["adaptive"] for r in rs];f=[r["fixed"] for r in rs];o=[r["rfc13"] for r in rs];l=[r["linear"] for r in rs]
        return dict(worlds=len(rs),adaptive_mse=float(np.mean([mass(r) for r in a])),
                    fixed_refit_mse=float(np.mean([mass(r) for r in f])),rfc13_mse=float(np.mean([mass(r) for r in o])),
                    linear_growth_mse=float(np.mean([mass(r) for r in l])),
                    linear_covered=sum(r["issued"] is not None for r in l),
                    linear_pair_products=sum(r["pair_products"] for r in l),
                    frozen_mse=float(np.mean([r["losses"][0] for r in a])),
                    covered=sum(r["issued"] is not None for r in a),
                    fixed_covered=sum(r["issued"] is not None for r in f),
                    rfc13_covered=sum(r["issued"] is not None for r in o),
                    pair_products=sum(r["pair_products"] for r in a),
                    fixed_pair_products=sum(r["pair_products"] for r in f),
                    dense_pair_products=len(rs)*80*g.schema.count,
                    motif_products=sum(r["motif_products"] for r in a),
                    probe_rows=sum(r["probe_rows"] for r in a),
                    steady_union=max(r["union_primitives"] for r in a))
    proposals=[r["adaptive"]["proposal"] for r in records if r["adaptive"]["proposal"] is not None]
    births=[p for p in proposals if p["accepted"]]
    models=[dict(digest=m.digest,parent=m.parent,features=m.features,primitives=len(primitives(m.features)),
                 cal_loss=m.cal_loss) for m in adaptive.models]
    # Query the final immutable models on truly fresh worlds (no updates).
    reentry={}
    for phase in ("A","B","C","D") if roles==8 else ("A","B"):
        s,b,y=g.world(phase)
        codes=np.asarray([g.schema.encode(s,e) for e in b])
        from morphogenesis import design
        target=np.asarray([y[e.event] for e in b])
        reentry[phase]=[float(np.mean((m.predict_design(design(codes,tuple(range(g.schema.count)),m.features,g.schema.step))-target)**2)) for m in adaptive.models]
    # Noise control begins with same initial model but unrelated fresh
    # future values. No declared regime or forced calibration failure.
    noise=Morphogenesis(w)
    nr=[]
    for _ in range(23):
        s,b,y=g.world("noise")
        nr.append(noise.observe(noise.issue(s,b),y))
    noise_proposals=[r["proposal"] for r in nr if r["proposal"] is not None]
    return dict(seed=seed,roles=roles,pairs=g.schema.count,motif_bank=len(adaptive.catalog),
                truth={k:sorted(v) for k,v in g.laws.items()},summary=aggregate(records),
                phases=[dict(phase=k,**aggregate([r for r in records if r["phase"]==k])) for k in sorted({r["phase"] for r in records})],
                models=models,proposals=proposals,births=len(births),exact_restores=restores,
                linear_births=len(linear.models)-1,
                buffer_restores=buffer_restores,checkpoint_bytes=len(blob),reentry_oracle_mse=reentry,
                noise_proposals=noise_proposals,noise_births=len(noise.models)-1,records=records),checkpoints


def group_control():
    schema=PairSchema(("a","b","c"),.005);rng=np.random.default_rng(1409)
    anchors={str(i):rng.normal(size=48) for i in range(12)}
    store=AnchorStore("group",anchors);groups=(("0","1"),("2","3","4"),("5","6"))
    b=GroupBinding("e","group",schema.roles,groups)
    q=pair_codes(schema,store,b,schema.indices(tuple(range(schema.count))))
    expected=[]
    for i,j in schema.pairs:
        dots=[store.vectors[store.lookup[a]]@store.vectors[store.lookup[c]] for a in groups[i] for c in groups[j]]
        expected.append(int(np.floor(np.mean(dots)/schema.step+.5+1e-10)))
    assert q==tuple(expected)
    # Exact singleton parity, joint rotation invariance for group view.
    b1=RoleBinding("e1","group",schema.roles,("0","2","5"))
    singleton=GroupBinding("e1","group",schema.roles,(("0",),("2",),("5",)))
    rot=np.linalg.qr(rng.normal(size=(48,48)))[0]
    rotated=AnchorStore("group",{k:v@rot for k,v in anchors.items()})
    assert pair_codes(schema,store,singleton,schema._all_ix)==schema.encode(store,b1)
    assert pair_codes(schema,rotated,b,schema._all_ix)==q
    return dict(explicit_groups=[len(g) for g in groups],cross_mean_exact=True,singleton_parity=True,rotation_invariant=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir");p.add_argument("--pilot",action="store_true");a=p.parse_args()
    configs=[(1297,8)] if a.pilot else [(s,8) for s in SEEDS]+[(1381,32)]
    trials=[]
    for seed,roles in configs:
        r,checkpoints=run(seed,roles);trials.append(r)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(parents=True,exist_ok=True)
            for k,v in checkpoints.items():(d/f"{seed}-{k}.json").write_bytes(v)
        print(json.dumps({k:v for k,v in r.items() if k not in ("records","proposals","noise_proposals")},indent=2),flush=True)
    # Predeclared acceptance gates, not timings or synthetic headline targets.
    if not a.pilot:
        for t in trials:
            expected=("A","B","C","D") if t["roles"]==8 else ("A","B")
            assert t["births"]==len(expected)-1 and t["noise_births"]==0 and t["buffer_restores"]>0
            assert len(t["noise_proposals"])>=1 and all(not p["accepted"] for p in t["noise_proposals"])
            assert [m["features"] for m in t["models"]]==[tuple(tuple(f) for f in t["truth"][k]) for k in expected]
            assert all(min(v)<.015 for v in t["reentry_oracle_mse"].values())
            assert t["summary"]["adaptive_mse"]<t["summary"]["fixed_refit_mse"]
            if t["roles"]==8:
                assert t["summary"]["adaptive_mse"]<t["summary"]["linear_growth_mse"]
                assert any(p["accepted"] and p["pruned"] for p in t["proposals"])
    Path(a.out).write_text(json.dumps(dict(schema="rfc14-morphogenesis-v1",trials=trials,group_control=group_control()),indent=2,allow_nan=False))

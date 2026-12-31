"""Archived real native measurements as HKB source facts; no native replay.

Synthetic VASA view and synthetic independently frozen relation operators.
Four opaque lab measurement-codec addresses are used only for numeric controls,
not asserted meanings of canonical HMCE categories.
"""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,PATHS,calibration,read_packet,target
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,ParameterSpec
from experiments.knowledge_core_unification.hkb.contract import LABELS,SPATIAL_EVENT,decode,Query
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.example import vertex
from experiments.knowledge_core_unification.hkb.relation_example import event
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.trajectory import freeze
from experiments.knowledge_core_unification.hmce.vsa2_projector.atlas_benchmark import World
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Catalog
from experiments.knowledge_core_unification.global_merge.unified_read import read,current

FILES={8311:"7f8789a990362009eb3f3a301386fa74d30b7246388c9cd80348706ba3bb2649",
       8317:"af1757585abec85a9557f55e6411676f589e964e1064d07ad2c9c90c33ee0185"}
SLOTS=(8,9,17,27)
BASE=Path(__file__).resolve().parents[1]/"hmce/vsa2_resonance"

def source_docs():
    docs={}
    for seed,sha in FILES.items():
        raw=(BASE/f"results_sequence_seed{seed}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        j=json.loads(raw);assert j["complete"] and j["seed"]["seed"]==seed
        arm=j["seed"]["arms"]["full_resonance"];assert arm["rollback_exact"]
        docs[seed]={phase:{r["case"]:r for r in arm[phase]["outputs"]} for phase in ("after_A","after_B")}
    return docs

def measured(row):
    flags=(row["completed_correct"],row["learned_eos"],row["eventless_decisions"]==0)
    assert all(type(v) is bool for v in flags)
    count=row["decision_count"];assert type(count) is int and 0<=count<64
    state={i:tuple(vertex(2 if x else 0)) for i,x in zip(SLOTS[:3],flags,strict=True)}
    state[SLOTS[3]]=tuple(vertex(2))
    levels={LABELS[i]:int(x)*63 for i,x in zip(SLOTS[:3],flags,strict=True)}
    levels[LABELS[SLOTS[3]]]=count
    return state,levels

def packet(docs,seed,case,phase):
    row=docs[seed][phase][case];st,levels=measured(row)
    return event("measure-"+case,f"native-seed-{seed}",case,"sense","measurement",
                 partition="fit",source=f"sha256-{FILES[seed]}-{phase}-{case}",
                 scope=HOME[0],context=HOME[1],time=HOME[2],version=SPATIAL_EVENT,
                 before={},after={LABELS[i]:list(v) for i,v in st.items()},
                 before_levels={},after_levels=levels,
                 intervals={"decision_count":{"low":row["decision_count"],"high":row["decision_count"],"unit":"count"}})

def run(width):
    docs=source_docs();a=list(docs[8311]["after_A"]);new=[k for k in docs[8311]["after_B"] if k not in a]
    assert set(a)==set(docs[8317]["after_A"]) and set(a+new)==set(docs[8317]["after_B"])
    body=KnowledgeBody("archive-measurements",a+new+["unseen-case","measurement"],
        {"sense":("agent","patient")},parameters=(ParameterSpec("decision_count","int64","count",0,63),))
    for src in FILES:
        for k in a:body.write(packet(docs,src,k,"after_A"))
    seed=9421;m=Memory.acquire(body,("sense",),width=width,seed=seed)
    frozen=Memory.acquire(KnowledgeBody.loads(body.dumps()),("sense",),width=width,seed=seed)
    s=World(seed);s.ctx=HOME[1];atlas=Catalog("archive-fixture")
    atlas.birth(s.ctx,s.obs(s.x(0,128)),s.obs(s.x(0,48)),s.obs(s.x(4,48)))
    cal,maps,_=calibration(seed);theta=freeze(cal,HOME,("a","b"));path=PATHS[0];view=s.x(0,1)[0]
    q={k:read_packet(k) for k in a+new+["unseen-case"]}
    def r(mem,k):return read(mem,theta,q[k],atlas,view,path)
    def check(frame,row):
        st,_=measured(row);truth=target(st,path,maps);actual=dict(decode(frame.trajectory)["inferred"])
        assert set(actual)=={LABELS[i] for i in truth}
        for i,p in truth.items():np.testing.assert_allclose(actual[LABELS[i]],p,atol=1e-10,rtol=0)
    flat_count=0
    def flat(mem,k,frame):
        nonlocal flat_count
        facts=factual(mem.owner,Query.parse(q[k]))
        if facts.evidence.status!="observed":expected=facts.evidence.status
        elif facts.conflict_mask or facts.insufficient_mask:expected="disputed_field"
        elif facts.micro_mask!=facts.paired.mask or not facts.paired.rows:expected="incomplete_field"
        else:
            expected="inferred";truth=target({i:p for i,_,p in facts.paired.rows},path,maps)
            actual=dict(decode(frame.trajectory)["inferred"])
            assert set(actual)=={LABELS[i] for i in truth}
            for i,p in truth.items():np.testing.assert_allclose(actual[LABELS[i]],p,atol=1e-10,rtol=0)
        assert frame.status==expected
        flat_count+=1
    old={k:r(m,k) for k in a};before={k:r(frozen,k) for k in new}
    assert all(x.status=="unknown" for x in before.values());pins=(m.generation,theta.digest,atlas.digest())
    for k in a:assert old[k].status=="inferred";check(old[k],docs[8311]["after_A"][k])
    counts=Counter();receipts={}
    for k in new:
        for src in FILES:
            prior=m;rc=body.write(packet(docs,src,k,"after_B"));receipts[(k,src)]=rc.receipt
            assert r(prior,k).status=="stale";m=m.refresh();frame=r(m,k);counts[(src,frame.status)]+=1
            if src==8311:assert frame.status=="insufficient_evidence"
            elif measured(docs[8311]["after_B"][k])==measured(docs[8317]["after_B"][k]):
                assert frame.status=="inferred";check(frame,docs[8311]["after_B"][k])
            else:assert frame.status=="disputed_field";assert not decode(frame.trajectory)["inferred"]
            assert frame.theta==pins[1] and frame.atlas==pins[2] and r(frozen,k)==before[k]
            flat(m,k,frame)
    for k in a:
        v=r(m,k);check(v,docs[8311]["after_A"][k]);assert decode(v.trajectory)["facts"]==decode(old[k].trajectory)["facts"]
        flat(m,k,v)
    assert r(m,"unseen-case").status=="unknown"
    good=next(k for k in new if measured(docs[8311]["after_B"][k])==measured(docs[8317]["after_B"][k]))
    prior=r(m,good);body.revoke(receipts[(good,8311)]);assert not current(m,theta,q[good],atlas,view,path,prior)
    assert r(m,good).status=="stale";m=m.refresh();assert r(m,good).status=="insufficient_evidence"
    flat(m,good,r(m,good));assert all(r(m,k).status=="inferred" for k in a);assert m.generation!=pins[0]
    return dict(width=width,source_sha=FILES,counts={f"{k[0]}:{k[1]}":v for k,v in sorted(counts.items())},
                frozen_unknown=len(new),prior_retained=len(a),revoked="insufficient_evidence",flat_exact=flat_count,
                theta=theta.digest,atlas=atlas.digest(),no_native_activation=True)

if __name__=="__main__":
    print(json.dumps([run(w) for w in (256,512)],indent=2,sort_keys=True))

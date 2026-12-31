"""Actual Flat sense/identity source -> existing HKB fact and field query."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from .bridge import Reader,LocationReceipt
from ..purple_vsa2_context_consensus_p125.training import training
from ..purple_vsa2_context_sense_p124.native import DOMAINS,CELLS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments,point
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.relation_example import event
from ..hkb.contract import decode,encode
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10451,10453)
ACTORS=("Talia","Ronan")
LOCATION="knowledge-lab"
SCOPES_LIST=tuple(SCOPES)
PREDS=tuple(c[2] for c in CELLS)
MISSING=(1,7,2)
CHANGE=(0,0,0)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,plain=training(core);J=Memory();N=Memory()
    for i,(a,b) in enumerate((("Sol","Rita"),("Yara","Uma"))):
        c=capture(core,a,b,"met"," by phone and over the telephone.")
        _,v,s,h=c;post=segments(v,s)[2][:-len(plain)]
        pairs=set()
        for r in D.rows:
            if r.label!="contact" or post[:len(r.view)]!=r.view:continue
            for other in D.rows:
                if other.label=="contact" and post[-len(other.view):]==other.view and len(post)>len(r.view)+len(other.view):
                    pairs.add(post[len(r.view):-len(other.view)])
        assert len(pairs)==1
        J=J.write(Observation(h,f"connector-{i}","predicate",next(iter(pairs)),"and"),expected_digest=J.digest)
    for i,actor in enumerate(ACTORS):
        for j,other in enumerate(("Mila","Hector")):
            _,v,s,h=capture(core,actor,other,"met",".")
            x,y=s[0];view=tuple(point(t) for t in v[x:y])
            N=N.write(Observation(h,f"identity-{i}-{j}","predicate",view,f"actor-{i}"),expected_digest=N.digest)
    C=Compiled(M,256,seed)
    names=[f"actor-{i}" for i in range(2)]+["replacement"]+[f"target-{i}-{j}-{k}" for i in range(2) for j in range(8) for k in range(3)]
    owner=ExperienceCore(KnowledgeBody("sense-facts",names,{p:("agent","patient") for p in PREDS}),"sense-facts",scope="plain")
    def fact(i,j,k,w,revision=0,target=None):
        d=(i+2*j+k+revision)%3;e=(2*i+j+2*k+revision)%3
        target=f"target-{i}-{j}-{k}" if target is None else target
        key=f"fact-{i}-{j}-{k}"
        return event(key,f"group-{i}-{j}-{k}-{w}",f"actor-{i}",PREDS[j],target,partition="fit",revision=revision,
                     scope=SCOPES_LIST[k],context=LOCATION,time=0,
                     after={"trend":vertex(d),"warning":vertex(e)},after_levels={"trend":5+j+k+revision,"warning":12+i+j+revision})
    packets=tuple(fact(i,j,k,w) for i in range(2) for j in range(8) for k in range(3) if (i,j,k)!=MISSING for w in (0,1))
    owner.revise(packets,expected_digest=owner.digest())
    reader=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    def apply(reader,c,ctx,location_scope=None,location_context=LOCATION,wrong_source=False):
        _,v,s,h=c;r=ContextReceipt.from_observation(ctx,h,v,s)
        loc=LocationReceipt.from_observation(ctx if location_scope is None else location_scope,location_context,0,h,v,s)
        return reader.read(owner,G,L,D,S,J,C,N,v,s,r,loc,expected_source=("0"*64 if wrong_source else h),
                    expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,C.pin),expected_names=N.digest)
    def source(i,j,k,passive):
        lex,dom,sense=CELLS[j];a,b=(ACTORS[i],"Witness") if not passive else ("Witness",ACTORS[i])
        mid=lex if not passive else "was "+lex+" by"
        m0,m1=DOMAINS[dom]
        return capture(core,a,b,mid,m0+" and"+m1+SCOPES[SCOPES_LIST[k]])
    queries={(i,j,k,p):source(i,j,k,p) for i in range(2) for j in range(8) for k in range(3) for p in (0,1)}
    pin=owner.digest();old={}
    source_geometry=sha256()
    for c in queries.values():
        source_geometry.update(c[3].encode());source_geometry.update(np.asarray(c[1],dtype="<f4").tobytes())
        source_geometry.update(np.asarray(c[2],dtype="<i4").tobytes())
    counts=Counter()
    for key,c in queries.items():
        i,j,k,p=key;r=apply(reader,c,SCOPES_LIST[k]);old[key]=r
        if key[:3]==MISSING:
            assert r.status=="unknown" and r.identity is None and r.field is None
            counts["absent_fact_unknown"]+=1
        else:
            assert r.status=="observed_in_scope" and r.identity==f"target-{i}-{j}-{k}" and r.field is not None
            counts["observed_correct"]+=1
        assert not r.execution_permitted
    assert owner.digest()==pin
    # Change an externally attested fact, not semantic candidate M.
    i,j,k=CHANGE;A=queries[i,j,k,0];before=old[i,j,k,0]
    owner.revise((fact(i,j,k,0,1,"replacement"),),expected_digest=owner.digest())
    assert apply(reader,A,"plain").status=="stale_owner"
    partial=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    assert apply(partial,A,"plain").status=="conflict"
    owner.revise((fact(i,j,k,1,1,"replacement"),),expected_digest=owner.digest())
    current=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    for key,c in queries.items():
        r=apply(current,c,SCOPES_LIST[key[2]])
        if key[:3]==CHANGE:
            assert r.status=="observed_in_scope" and r.identity=="replacement" and r.field!=before.field
            counts["revised_correct"]+=1
        else:
            v=old[key];assert r.status==v.status and r.identity==v.identity and r.frame==v.frame
            if r.field is not None:np.testing.assert_allclose(r.field,v.field,rtol=0.,atol=1e-8)
            counts["retained"]+=1
    # Candidate scope is not an implicit authorization to query another scope.
    for q in (apply(current,A,"plain",location_scope="imagined"),
              apply(current,A,"plain",wrong_source=True)):
        assert q.status in ("scope_disagreement","foreign_location") and q.key is None
        counts["foreign_refused"]+=1
    assert apply(current,A,"plain",location_context="other").status=="unknown"
    unknown=capture(core,"UnknownName","Witness","called"," by phone.")
    assert apply(current,unknown,"plain").status=="unknown_identity"
    contradictory=capture(core,ACTORS[0],"Witness","called"," by phone and by name.")
    assert apply(current,contradictory,"plain").status=="no_query"
    counts["identity_scope_conflict_refused"]+=3
    # One independent factual witness revoked (not a sense source).
    _,body=owner.views();s=decode(fact(i,j,k,0,1,"replacement"))["source"]
    owner.revise(revocations=(_receipt(body._active[s][0]),),expected_digest=owner.digest())
    final=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    assert apply(final,A,"plain").status=="insufficient_evidence"
    counts["revocation_insufficient"]+=1
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,counts=dict(counts),fact_sources=len(packets),sense_memory=M.digest,
                source_geometry_sha256=source_geometry.hexdigest(),grammar_pin=G.digest,name_pin=N.digest,domain_pin=D.digest,scope_pin=S.digest,sense_code_pin=C.pin,
                memory256=final.m256.generation,memory512=final.m512.generation,
                initial_owner=pin,final_owner=owner.digest(),gate=True,allocation256=final.m256.allocation(),allocation512=final.m512.allocation())

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=trial(core,seed);out[str(seed)]=r;print(r,flush=True)
            a.out.write_text(json.dumps(dict(scope="P127_actual_source_sense_to_HKB_M",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()

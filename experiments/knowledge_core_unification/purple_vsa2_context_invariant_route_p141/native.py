"""Actual source invariant variants and one shared semantic HKB owner."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import Aware,read_alias
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,HELD_PAIRS
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,point
from ..purple_vsa2_witnessed_invariants_p115.native import vector
from ..purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding
from ..purple_vsa2_invariant_persistence_p123.persist import PersistentBinding
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.relation_example import event
from ..hkb.contract import decode
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10541,10543)
CONTEXT="knowledge-lab"
SENSOR="actual-structural-64d"
FORMS=ALIASES[:4]
CAL=(("Adele","Bruno"),("Celia","Dorian"),("Elise","Farid"),("Greta","Hassan"))

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);N=Memory()
    for i,b in enumerate(("Mila","Hector")):
        _,v,s,h=capture(core,"Talia",b,"met",".");x,y=s[0]
        N=N.write(Observation(h,f"identity-{i}","predicate",tuple(point(t) for t in v[x:y]),"actor"),expected_digest=N.digest)
    senses=tuple(sorted(x[3] for x in FORMS));registry=Registry("sense-coords","semantic-rel",(CONTEXT,),senses);sch=registry.digest()
    ids=["actor","struct-source","struct-sensor"]+["target-"+s for s in senses]
    owner=ExperienceCore(KnowledgeBody("variant-owner",ids,{registry.family:("agent","patient"),"structure":("observer","view")}),"variant-owner",scope="plain")
    def source(a,b,lex,d,actor):
        return capture(core,a,b,lex if actor==0 else "was "+lex+" by",DOMAINS[d][1]+".")
    def packet(c,sense):
        text,v,s,h=c;ctx=registry.coordinate(CONTEXT,sense,expected_schema=sch)
        raw=event("structure-"+h,"structure-"+h,"struct-source","structure","struct-sensor",source="raw-"+h,
                  scope="plain",context=ctx,time=0)
        return Experience(raw,SENSOR,vector(v,s))
    cohorts={s:([],[]) for s in senses};cell={}
    for surface,canonical,d,sense,_ in FORMS:
        for actor in (0,1):
            for lex in (canonical,surface):
                for i,(a,b) in enumerate(CAL):
                    c=source(a,b,lex,d,actor);e=packet(c,sense);cohorts[sense][int(i>=2)].append(e)
                    key=(sense,lex,actor)
                    if key not in cell:cell[key]=e.point
                    else:assert cell[key]==e.point
    for s in senses:
        assert len({v for k,v in cell.items() if k[0]==s})==4
    facts=[]
    for i,sense in enumerate(senses):
        for j in (0,1):
            facts.append(event("fact-"+sense,"fact-group-"+sense+"-"+str(j),"actor",registry.family,"target-"+sense,
                               partition="fit",scope="plain",context=registry.coordinate(CONTEXT,sense,expected_schema=sch),time=0,
                               after={"trend":vertex(i%3)},after_levels={"trend":i}))
    packets=[e.packet for f,c in cohorts.values() for e in f+c]+facts
    owner.revise(tuple(packets),expected_digest=owner.digest())
    sides={}
    for sense,(f,c) in cohorts.items():
        ctx=registry.coordinate(CONTEXT,sense,expected_schema=sch)
        b=InvariantBinding(InvariantAtlas("invariant-"+sense,ctx,SENSOR))
        b=b.acquire(owner,f,c,(),expected_owner=owner.digest(),expected_atlas=b.atlas.digest())
        sides[sense]=PersistentBinding.seal(owner,b,expected_owner=owner.digest())
    def views():return {s:p.refresh(owner,expected_owner=owner.digest()) for s,p in sides.items()}
    active=views()
    def context_candidate(c,scope="plain"):
        _,v,s,h=c;rec=ContextReceipt.from_observation(scope,h,v,s)
        return read_alias(G,L,D,S,J,aware,v,s,rec,expected_source=h,
                          expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin))
    def route(c,active,scope="plain"):
        q=context_candidate(c,scope)
        if q.status!="candidate_only":return "no_route",None,None
        if q.sense not in active:return "unknown_sense",None,None
        ctx=registry.coordinate(CONTEXT,q.sense,expected_schema=sch)
        v=vector(c[1],c[2])
        r=active[q.sense].read(owner,v,"plain",ctx,SENSOR)
        assert not r.execution_permitted
        return r.status,q.sense,r.space
    ids_by_cell={}
    for k,v in cell.items():
        s=k[0];r=active[s].read(owner,v,"plain",registry.coordinate(CONTEXT,s,expected_schema=sch),SENSOR)
        assert r.status=="candidate_only";ids_by_cell[k]=r.space
    counts=Counter()
    for a,b in HELD_PAIRS:
        for surface,canonical,d,sense,_ in FORMS:
            for lex in (canonical,surface):
                for actor in (0,1):
                    c=source(a,b,lex,d,actor)
                    assert route(c,active)==("candidate_only",sense,ids_by_cell[sense,lex,actor])
                    counts["held_invariant"]+=1
    # Grounded actor read through same source, same semantic coordinate;
    # all geometry sample packets are separate structure predicate.
    reader=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    def fact_read(reader,c):
        _,v,s,h=c;rec=ContextReceipt.from_observation("plain",h,v,s);loc=LocationReceipt.from_observation("plain",CONTEXT,0,h,v,s)
        return reader.read(owner,registry,G,L,D,S,J,aware,N,v,s,rec,loc,expected_source=h,
                           expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin),expected_names=N.digest)
    fact_queries={};fact_before={}
    for surface,canonical,d,sense,_ in FORMS:
        for lex in (canonical,surface):
            for actor in (0,1):
                a,b=("Talia","Witness") if actor==0 else ("Witness","Talia")
                c=source(a,b,lex,d,actor);k=(sense,lex,actor);fact_queries[k]=c
                assert route(c,active)[0]=="candidate_only"
                f=fact_read(reader,c);assert f.status=="observed_in_scope" and f.identity=="target-"+sense
                fact_before[k]=f;counts["grounded_fact"]+=1
    # One structural witness revoked; fact evidence never revoked.
    sense=FORMS[0][3];key=(sense,FORMS[0][1],0)
    target=cohorts[sense][0][0];assert target.point==cell[key]
    _,body=owner.views();pin=_receipt(body._active[decode(target.packet)["source"]][0])
    owner.revise(revocations=(pin,),expected_digest=owner.digest())
    assert route(fact_queries[key],active)[0]=="stale_owner"
    now=views()
    for k,c in fact_queries.items():
        result=route(c,now)
        if k==key:assert result[0]=="insufficient_support";counts["local_geometry_lost"]+=1
        else:assert result==("candidate_only",k[0],ids_by_cell[k]);counts["other_variants_retained"]+=1
    reread=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    for k,c in fact_queries.items():
        f=fact_read(reread,c);old=fact_before[k]
        assert f.status==old.status and f.frame==old.frame and f.key==old.key and f.identity==old.identity
        np.testing.assert_allclose(f.field,old.field,rtol=0.,atol=1e-8)
        counts["fact_retained_despite_geometry"]+=1
    # Explicit scope/context refusal, no numeric code grants cross-context access.
    assert route(fact_queries[key],now,"imagined")[0]=="no_route"
    other=next(s for s in senses if s!=sense)
    assert now[sense].read(owner,cell[key],"plain",registry.coordinate(CONTEXT,other,expected_schema=sch),SENSOR).status=="wrong_context"
    cold=ExperienceCore.restore(owner.snapshot())
    for s,p in sides.items():
        q=PersistentBinding.restore(p.snapshot(),cold,expected_owner=cold.digest())
        assert q.refresh(cold,expected_owner=cold.digest()).atlas.snapshot()==now[s].atlas.snapshot()
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,counts=dict(counts),source_cells=len(cell),structure_sources=64,factual_sources=len(facts),
                sidecar_pins={s:p.digest() for s,p in sides.items()},owner=owner.digest(),cold_restore=True,gate=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P141_actual_context_invariant_fact",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()

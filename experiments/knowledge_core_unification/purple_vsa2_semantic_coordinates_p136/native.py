"""Actual source qualification, typed coordinate HKB read vs sense-predicate shards."""
import argparse,json,random,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from .address import Registry
from ..purple_vsa2_sense_pages_p133.native import WORDS,DOMAINS
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence,read,validate_lanes
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory as AnchorMemory,fit,segments,point
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.relation_example import event
from ..hkb.contract import decode
from ..hkb.example import vertex
from ..hkb.superposition import Memory,_probe,values
from ..hkb.joint import factual
from ..purple_vsa2_sense_batch_p128.batch import BatchMemory
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10511,10513)
CONTEXT="knowledge-lab"
MISSING="sense-47-d2"
CHANGE="sense-0-d0"

def source_panel(core,seed):
    rows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","helped"),("Carol","David","greeted"),
                                  ("Erin","Frank","helped"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,w,t,j=capture(core,b,a,"was "+verb+" by",".")
        rows.append(Pair("grammar-"+str(i),h,j,segments(v,s)[1],segments(w,t)[1],0,1))
    G=fit(rows);L=AnchorMemory();D=AnchorMemory();S=AnchorMemory();N=AnchorMemory();M=SenseMemory()
    for i,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
        _,v,s,h=capture(core,a,b,"met",".")
        S=S.write(Observation(h,f"scope-{i}","scope",segments(v,s)[2],"plain"),expected_digest=S.digest)
    plain=next(r.view for r in S.rows)
    for i,(d,mark) in enumerate(DOMAINS.items()):
        for j,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
            _,v,s,h=capture(core,a,b,"met",mark+".")
            post=segments(v,s)[2];assert post[-len(plain):]==plain
            D=D.write(Observation(h,f"domain-{i}-{j}","predicate",post[:-len(plain)],d),expected_digest=D.digest)
    for j,b in enumerate(("Mila","Hector")):
        _,v,s,h=capture(core,"Talia",b,"met",".");a,b=s[0]
        N=N.write(Observation(h,f"actor-{j}","predicate",tuple(point(x) for x in v[a:b]),"actor"),expected_digest=N.digest)
    P=None;last=0
    for load in (8,24,48):
        for i in range(last,load):
            lex=WORDS[i]
            for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
                _,v,s,h=capture(core,a,b,lex,".")
                L=L.write(Observation(h,f"lex-{i}-{j}","predicate",segments(v,s)[1],lex),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                sense=f"sense-{i}-{d}"
                for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
                    c=capture(core,a,b,lex,mark+".");_,v,s,h=c;_,mid,post=segments(v,s)
                    assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==d
                    M=M.write(Evidence(h,f"sense-{i}-{d}-{j}",lex,d,sense),expected_digest=M.digest)
        P=Stable.compile(M,512,seed,False,P);last=load
    validate_lanes(G,L,D,S,M)
    seen={r.source for x in (L,D,S,M) for r in x.rows}|set(G.sources)
    assert not {r.source for r in N.rows}&seen
    source_rows=[];refused=[]
    for i,lex in enumerate(WORDS):
        for d,mark in DOMAINS.items():
            for passiv in (0,1):
                a,b=("Talia","Witness") if not passiv else ("Witness","Talia")
                c=capture(core,a,b,lex if not passiv else "was "+lex+" by",mark+".");_,v,s,h=c
                r=ContextReceipt.from_observation("plain",h,v,s)
                q=read(G,L,D,S,P,v,s,r,expected_source=h,expected_pins=(G.digest,L.digest,D.digest,S.digest,P.pin))
                if q.status!="candidate_only":
                    refused.append((i,d,passiv,q.status));continue
                a,b=s[q.role];actor=N.read("predicate",tuple(point(x) for x in v[a:b]))
                assert q.sense==f"sense-{i}-{d}" and actor=="actor" and q.role==passiv and not q.fact_authority
                source_rows.append((h,q.sense,actor))
    return source_rows,refused,P.pin

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    rows,refused,pin=source_panel(core,seed)
    senses=tuple(sorted(f"sense-{i}-{d}" for i in range(48) for d in DOMAINS))
    registry=Registry("sense-coords","semantic-rel",senses)
    sch=registry.digest()
    ids=["actor","replacement"]+[f"target-{x}" for x in senses]
    # Two independent comparator owners; fixture alone writes exact external
    # packets, no source candidate used for admission.
    # Shared contract additionally caps one HKB Body at 128 predicates.
    # Strong direct reference uses minimum 2 isolated comparator owners,
    # each with <=32-predicate Memory shards; no proposed new fact owner.
    try:KnowledgeBody("oversized",ids,{q:("agent","patient") for q in senses})
    except ValueError:pass
    else:raise AssertionError("expected bounded HKB predicate inventory")
    A=[]
    for i in range(0,len(senses),128):
        ps=senses[i:i+128];ns="direct-"+str(i//128)
        A.append((ExperienceCore(KnowledgeBody(ns,ids,{q:("agent","patient") for q in ps}),ns,scope="plain"),ps))
    B=ExperienceCore(KnowledgeBody("coordinate",ids,{"semantic-rel":("agent","patient")}),"coordinate",scope="plain")
    def targets(mode):
        return A if mode=="direct" else [(B,(registry.family,))]
    def owner_for(mode,sense):
        return next(o for o,ps in targets(mode) if mode=="coordinate" or sense in ps)
    def packet(s,g,mode,revision=0,replacement=False):
        i=senses.index(s);target="replacement" if replacement else "target-"+s
        pred=s if mode=="direct" else registry.family
        ctx=CONTEXT if mode=="direct" else registry.coordinate(CONTEXT,s,expected_schema=sch)
        return event("fact-"+s,"group-"+s+"-"+str(g),"actor",pred,target,partition="fit",revision=revision,
                     scope="plain",context=ctx,time=0,
                     after={"trend":vertex((i+revision)%3)},after_levels={"trend":i%63})
    for mode in ("direct","coordinate"):
        for owner,ps in targets(mode):
            eligible=senses if mode=="coordinate" else ps
            pk=[packet(s,g,mode) for s in eligible if s!=MISSING for g in (0,1)]
            for i in range(0,len(pk),256):owner.revise(tuple(pk[i:i+256]),expected_digest=owner.digest())
    # Demonstrate shared Memory inventory separately.
    _,a,_,_,_=A[0][0]._active()
    try:Memory.acquire(a,A[0][1],width=256)
    except ValueError:pass
    else:raise AssertionError("expected bounded Memory predicate inventory")
    def eval_owner(owner,mode,width,selected=rows,context=CONTEXT,scope="plain",time_key=0):
        owners=targets(mode);generation=tuple(o.digest() for o,_ in owners)
        start=time.perf_counter();mem=[];index={}
        for o,ps in owners:
            _,body,_,_,_=o._active()
            for i in range(0,len(ps),32):
                pred=ps[i:i+32];m=Memory.acquire(body,pred,width=width)
                idx=len(mem);mem.append(m)
                for k in pred:index[k]=idx
        compile_s=time.perf_counter()-start
        batch=[BatchMemory(m,"bulk_svd") for m in mem]
        allocation={k:sum(m.allocation()[k] for m in mem) for k in ("pages","slots","payload","directory","generation_and_epoch")}
        out=[];t0=time.perf_counter()
        try:
            for h,sense,actor in selected:
                key=(scope,context,time_key,sense,"agent",actor,"patient") if mode=="direct" else registry.key(scope,context,time_key,sense,actor,expected_schema=sch)
                m=batch[index[key[3]]];f=factual(m.owner,_probe(key))
                if f.evidence.status!="observed":
                    out.append((h,sense,f.evidence.status,None,None));continue
                result=m.recover(key);assert result[0]=="recovered"
                v=values(result[1]);np.testing.assert_allclose(v,values(f.paired),rtol=0.,atol=1e-8)
                out.append((h,sense,"observed",f.evidence.identity,tuple(map(float,v))))
        finally:
            for b in batch:b.close()
        assert tuple(o.digest() for o,_ in owners)==generation
        return out,dict(compile_s=compile_s,read_s=time.perf_counter()-t0,owners=len(owners),memories=len(mem),allocation=allocation,
                        page_reconstructions=sum(b.reconstructed for b in batch))
    def parity(a,b):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x[:4]==y[:4]
            if x[4] is not None:np.testing.assert_allclose(x[4],y[4],rtol=0.,atol=1e-8)
    base={};reports=[]
    for width in (256,512):
        x,am=eval_owner(A,"direct",width);y,bm=eval_owner(B,"coordinate",width);parity(x,y)
        assert all(r[2]=="unknown" if r[1]==MISSING else r[2]=="observed" and r[3]=="target-"+r[1] for r in x)
        base[width]=y;reports.append(dict(width=width,before={"direct":am,"coordinate":bm}))
    # Same qualified source address: one witness changes graph target,
    # explicit conflict then both corrected, not a language inference.
    for mode in ("direct","coordinate"):
        owner=owner_for(mode,CHANGE)
        owner.revise((packet(CHANGE,0,mode,1,True),),expected_digest=owner.digest())
        selected=[r for r in rows if r[1]==CHANGE]
        p,_=eval_owner(owner,mode,256,selected);assert all(r[2]=="conflict" for r in p)
        owner.revise((packet(CHANGE,1,mode,1,True),),expected_digest=owner.digest())
    for i,width in enumerate((256,512)):
        x,am=eval_owner(A,"direct",width);y,bm=eval_owner(B,"coordinate",width);parity(x,y)
        for old,new in zip(base[width],y):
            if new[1]==CHANGE:assert new[3]=="replacement" and new[4]!=old[4]
            else:parity([old],[new])
        reports[i]["after"]={"direct":am,"coordinate":bm}
    selected=[r for r in rows if r[1]==CHANGE]
    for ctx,scope,t in (("foreign","plain",0),(CONTEXT,"reported",0),(CONTEXT,"plain",1)):
        for mode,owner in (("direct",A),("coordinate",B)):
            out,_=eval_owner(owner,mode,256,selected,ctx,scope,t);assert all(x[2]=="unknown" for x in out)
    # Revocation only factual witness for changed sense; both schemas refuse.
    for mode in ("direct","coordinate"):
        owner=owner_for(mode,CHANGE)
        _,body=owner.views();s=decode(packet(CHANGE,0,mode,1,True))["source"]
        owner.revise(revocations=(_receipt(body._active[s][0]),),expected_digest=owner.digest())
        out,_=eval_owner(owner,mode,256,selected);assert all(r[2]=="insufficient_evidence" for r in out)
    try:registry.coordinate(CONTEXT,"unknown-sense",expected_schema=sch)
    except ValueError:pass
    else:raise AssertionError("unknown schema accepted")
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,source_qualified=len(rows),source_refused=refused,sense_pin=pin,
                sense_count=len(senses),reports=reports,exact_parity=True,local_revision=True,foreign_refused=True,revoke=True,
                gate=not refused)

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
        a.out.write_text(json.dumps(dict(scope="P136_actual_typed_semantic_coordinate_HKB",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()

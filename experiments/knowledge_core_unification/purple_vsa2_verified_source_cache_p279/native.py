"""Actual source alias -> same compact semantic HKB fact coordinate."""
import argparse,json,random,time
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_source_ingress_hkb_p276.ingress import issue,verified_view
from .cache import SourceCache
from ziwago.app import tokenizer as tokenizer
from ziwago.organism.trainer_handoff import data_sha256
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import AliasMemory,Aware
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,point
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.relation_example import event
from ..hkb.contract import decode
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(12013,12017)
CONTEXT="knowledge-lab"
MISSING=("book-custody","reported")
CHANGE=("call-contact","plain")

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,J,A=fixture(core);N=Memory()
    vocab,merges,cache=tokenizer._worker_bpe_state();tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def op():return data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))
    op_pin=op();proofs={};guard_counts=Counter();source_cache=SourceCache(f"owner-{seed}",256);bench=[];ordinal=0
    def projected(i):return core.get_vec64(i).detach().float().cpu().contiguous().numpy()
    def source_kw(h):return dict(source_pin=h,tokenizer_pin=tokpin,operator_pin=op_pin,split=tokenizer._GPT2_PAT.findall,encode=lambda piece:tokenizer._bpe_encode_piece(piece,vocab,merges,cache),project=projected,stop=core.CONTENT_STOP)
    def proof(c):
        text,v,s,h=c;ids=tuple(core.encode_text(text));kwargs=source_kw(h)
        if h not in proofs:
            r,pv=issue(text,ids,s,**kwargs);assert np.array_equal(pv,v);proofs[h]=r;guard_counts['issued']+=1
        r=proofs[h];v2,s2=verified_view(r,text,ids,expected_view=input_pin(v,s),**kwargs);assert np.array_equal(v2,v) and s2==s;guard_counts['verified']+=1;return r,v2,s2
    for i,b in enumerate(("Mila","Hector")):
        _,v,s,h=capture(core,"Talia",b,"met",".");x,y=s[0]
        N=N.write(Observation(h,f"identity-{i}","predicate",tuple(point(t) for t in v[x:y]),"actor"),expected_digest=N.digest)
    base=Compiled(M,512,seed);before=Aware(base,AliasMemory());after=Aware(base,A)
    senses=tuple(sorted({x[3] for x in ALIASES}));registry=Registry("sense-coords","semantic-rel",(CONTEXT,),senses)
    sch=registry.digest();ids=["actor","replacement"]+[f"target-{s}-{ctx}" for s in senses for ctx in SCOPES]
    owner=ExperienceCore(KnowledgeBody("source-sense",ids,{registry.family:("agent","patient")}),"source-sense",scope="plain")
    def packet(s,ctx,g,rev=0,changed=False):
        i=senses.index(s);c=tuple(SCOPES).index(ctx)
        return event("fact-"+s+"-"+ctx,"group-"+s+"-"+ctx+"-"+str(g),"actor",registry.family,
                     "replacement" if changed else "target-"+s+"-"+ctx,
                     partition="fit",revision=rev,scope=ctx,context=registry.coordinate(CONTEXT,s,expected_schema=sch),time=0,
                     after={"trend":vertex((i+c+rev)%3)},after_levels={"trend":i+c})
    owner.revise(tuple(packet(s,ctx,g) for s in senses for ctx in SCOPES if (s,ctx)!=MISSING for g in (0,1)),expected_digest=owner.digest())
    reader=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    initial_owner=owner.digest();mpins=(reader.m256.generation,reader.m512.generation)
    def apply(r,c,ctx,model=after,reg=registry,wrong=False):
        nonlocal ordinal
        text,observed,s0,h=c;receipt,_,_=proof(c);ids=tuple(core.encode_text(text));kwargs=source_kw(h)|dict(expected_view=input_pin(observed,s0));owner_key=f"owner-{seed}"
        # Warm cache using the same actual verified observation, not an HKB result.
        source_cache.read(receipt,text,ids,owner=owner_key,**kwargs)
        def execute(cached):
            if cached:
                (v,s),hit=source_cache.read(receipt,text,ids,owner=owner_key,**kwargs);assert hit
            else:v,s=verified_view(receipt,text,ids,**kwargs)
            rec=ContextReceipt.from_observation(ctx,h,v,s);loc=LocationReceipt.from_observation(ctx,CONTEXT,0,h,v,s)
            return r.read(owner,reg,G,L,D,S,J,model,N,v,s,rec,loc,expected_source=("0"*64 if wrong else h),expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,model.pin),expected_names=N.digest)
        order=(False,True) if ordinal%2==0 else (True,False);ordinal+=1;rows={};timed={}
        for mode in order:
            t=time.perf_counter_ns();rows[mode]=execute(mode);timed[mode]=time.perf_counter_ns()-t
        same(rows[False],rows[True]);bench.append(dict(rebuild=timed[False],cached=timed[True],order='AB' if not order[0] else 'BA'));return rows[False]
    def same(a,b):
        assert (a.status,a.candidate_status,a.key,a.identity,a.frame)==(b.status,b.candidate_status,b.key,b.identity,b.frame)
        if a.field is not None:np.testing.assert_allclose(a.field,b.field,rtol=0.,atol=1e-8)
        else:assert b.field is None
    queries={};original={};counts=Counter()
    for surface,canonical,domain,sense,other_domain in ALIASES:
        for actor in (0,1):
            a,b=("Talia","Witness") if actor==0 else ("Witness","Talia")
            for ctx,suff in SCOPES.items():
                pair=[]
                for mode,lex in (("canonical",canonical),("alias",surface)):
                    mid=lex if actor==0 else "was "+lex+" by"
                    c=capture(core,a,b,mid,DOMAINS[domain][1]+suff)
                    key=(sense,ctx,actor,mode);queries[key]=c
                    old=apply(reader,c,ctx,model=before)
                    if mode=="alias":assert old.status=="no_query";counts["alias_before_refused"]+=1
                    r=apply(reader,c,ctx);original[key]=r;pair.append(r)
                    if (sense,ctx)==MISSING:assert r.status=="unknown";counts["missing"]+=1
                    else:assert r.status=="observed_in_scope" and r.identity=="target-"+sense+"-"+ctx;counts["observed"]+=1
                    if mode=="canonical":same(old,r);counts["canonical_retained"]+=1
                    else:
                        neg=capture(core,a,b,mid,DOMAINS[other_domain][1]+suff)
                        assert apply(reader,neg,ctx).status=="no_query";counts["cross_domain_refused"]+=1
                same(*pair);counts["alias_same_key"]+=1
    assert owner.digest()==initial_owner and mpins==(reader.m256.generation,reader.m512.generation)
    # Alias-only evidence removal, same immutable fact generation.
    witness=next(r for r in A.rows if r.group=="alias-0-0")
    rev=A.revoke(witness.group,witness.revision,expected_digest=A.digest)
    for mode in ("canonical","alias"):
        c=queries[(*CHANGE,0,mode)]
        r=apply(reader,c,"plain",model=Aware(base,rev))
        assert r.status==("no_query" if mode=="alias" else "observed_in_scope")
    assert owner.digest()==initial_owner
    # Change independent fact (NOT alias), same source/sense and schema.
    s,ctx=CHANGE
    owner.revise((packet(s,ctx,0,1,True),),expected_digest=owner.digest())
    assert apply(reader,queries[(*CHANGE,0,"alias")],"plain").status=="stale_owner"
    pending=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    assert apply(pending,queries[(*CHANGE,0,"alias")],"plain").status=="conflict"
    owner.revise((packet(s,ctx,1,1,True),),expected_digest=owner.digest())
    current=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    for key,c in queries.items():
        r=apply(current,c,key[1])
        if key[:2]==CHANGE:assert r.identity=="replacement" and r.field!=original[key].field;counts["corrected_both"]+=1
        else:same(original[key],r);counts["protected"]+=1
    # Retire the schema ID, not fact content; candidate cannot query it.
    dead=registry.retire(s,expected_schema=sch)
    assert apply(current,queries[(*CHANGE,0,"alias")],"plain",reg=dead).status=="stale_schema"
    retired=Reader.compile(owner,dead,expected_owner=owner.digest(),expected_schema=dead.digest())
    assert apply(retired,queries[(*CHANGE,0,"alias")],"plain",reg=dead).status=="unqualified_schema"
    _,body=owner.views();sid=decode(packet(s,ctx,0,1,True))["source"]
    owner.revise(revocations=(_receipt(body._active[sid][0]),),expected_digest=owner.digest())
    final=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    for mode in ("canonical","alias"):
        assert apply(final,queries[(*CHANGE,0,mode)],"plain").status=="insufficient_evidence"
        counts["fact_revoked_both"]+=1
    # Same source receipt survives independent HKB M revisions; operator is fixed.
    assert op()==op_pin
    c=queries[(*CHANGE,0,'alias')];receipt,_,_=proof(c);text,v,s,h=c;ids=tuple(core.encode_text(text));kwargs=source_kw(h)
    bad=[{'operator_pin':'0'*64},{'source_pin':'0'*64},{'project':lambda i:projected(i)+1}]
    for change in bad:
        try:verified_view(receipt,text,ids,expected_view=receipt.view_sha,**(kwargs|change));raise AssertionError('forgery accepted')
        except ValueError:guard_counts['tamper_refused']+=1
    # Actual repeated observed mention occurrence: explicit two full BPE spans.
    repeated='Talia met Talia.';rid=tuple(core.encode_text(repeated));name=tuple(core.encode_text('Talia'));hits=[i for i in range(len(rid)-len(name)+1) if rid[i:i+len(name)]==name];assert len(hits)==2;s2=tuple((i,i+len(name)) for i in hits);rh=sha256(repeated.encode()).hexdigest();r,_=issue(repeated,rid,s2,**source_kw(rh));assert r.spans[0]!=r.spans[1];guard_counts['distinct_occurrences']+=1
    source_geometry=sha256()
    for c in queries.values():
        source_geometry.update(c[3].encode());source_geometry.update(np.asarray(c[1],dtype="<f4").tobytes());source_geometry.update(np.asarray(c[2],dtype="<i4").tobytes())
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,counts=dict(counts),source_geometry_sha256=source_geometry.hexdigest(),ingress_counts=dict(guard_counts),operator_pin=op_pin,benchmark=bench,whole_speed=sum(x["rebuild"] for x in bench)/sum(x["cached"] for x in bench),source_lexical=L.digest,source_identity=N.digest,sense_code=base.pin,owner_before=initial_owner,
                owner_after=owner.digest(),schema=sch,alias=A.digest,unchanged_fact_memory_on_alias=True,gate=True)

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
        a.out.write_text(json.dumps(dict(scope="P279_verified_source_cache",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()

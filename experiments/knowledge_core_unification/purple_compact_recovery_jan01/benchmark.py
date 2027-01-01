"""Fresh source-qualified recovery graphs and strongest concrete layouts."""
from pathlib import Path
from time import perf_counter
from collections import Counter
from dataclasses import asdict
import json,sys
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record,report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.compact_hybrid import CompactPage
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from ..purple_compact_sole_jan01.gate import CompactGate,initial_descriptors,combined_cost
from ..purple_compact_churn_jan01.gate import ChurnGate
from ..purple_compact_churn_jan01.planner import ChurnPolicy
from ..purple_compact_structure_jan01.benchmark import check
from .recovery import recover,RecoveryPolicy,certified_bounds

CASES=((22711,128,'dense','local'),(22717,256,'mixed','context'),(22723,128,'mixed','global'),(22729,256,'mixed','global'),(22731,128,'dense','global'),(22737,256,'mixed','local'),(22741,128,'dense','context'))
MODES=('context','triple','staged','flat','concrete')

def make(seed,n,regime,case):
    rng=np.random.default_rng(seed);hot=5 if case=='local'else 9 if case=='context'else 0;new_count=3 if case=='context'else 1;ids=[f'old-{i:04}'for i in range(n)];new=[f'new-{i}'for i in range(new_count)];body=KnowledgeBody('recovery-'+case+'-'+regime,ids+new+['sensor'],{'sense':('agent','patient')},deep_limit=4096);states={};places={}
    for i,w in enumerate(ids):
        c=33 if i<hot else (8,16,24,40,56)[i%5]if regime=='dense'else(1,3,7,9,13,16)[i%6]
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,c,replace=False)};place=('lab','hot'if i<hot else f'cold-{(i-hot)//6:03}',7);record(body,'obs-'+w,w,state,place=place);states[w]=state;places[w]=place
    for w in new:
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,33,replace=False)};place=('lab','hot'if hot else'new-context',7);states[w]=state;places[w]=place
    return body,states,places,hot,new

def fragmented_pages(body,seed,slots):
    pages=[]
    for s in slots:
        p=CompactPage.capture(body,(s,),256,seed,'hybrid')
        if p is None:p=CompactPage.capture(body,(s,),512,seed,'hybrid')
        if p is None:raise ValueError('concrete singleton codec refused')
        pages.append(p)
    return tuple(pages)

def setup(mode,seed,n,regime,case,raw_cap=None,combined_cap=None):
    body,states,places,hot,new=make(seed,n,regime,case);base=CodecPolicy(('sense',),seed,'compact','sticky',1<<24,256<<10,128<<10)
    ds=initial_descriptors(body,Incidence(body),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));frag=fragmented_pages(body,seed,ss);raw=sum(raw_cost(p.slots,p.width,p.geo)for p in frag)
    if raw_cap is not None:assert raw==raw_cap
    p=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else'context'if mode=='context'else'sticky',raw,256<<10,128<<10)
    g=CompactGate(body,p,1<<30)if mode in ('context','flat')else ChurnGate(body,p,1<<30,ChurnPolicy(absorb_triples=8))
    red=tuple(Write(report('obs-'+w,'red',w,states[w],place=places[w]),None)for w in new);d=g.commit(g.prepare(g.issued,red))
    if mode=='flat':m=g.build_candidate(d)
    else:
        # Prior pages are actual source-qualified, single M and exact immutable raw cap.
        # They are reissued after red witnesses whose qualified inventory is unchanged.
        m=CompactM.assemble(body,p,d.epoch,frag)
    r=g.issue(m,d);assert r.current();wire=g.allocation()['combined']
    if combined_cap is not None:g.combined_budget=combined_cap
    return g,states,places,hot,new,raw,wire

def concrete(g,d,hot,new,case):
    ss={k:Slot(k,int(v[0],16),v[1])for k,v in records(d.root).items()};old=g.issued.pages
    if case in ('local','context'):
        chosen=sorted((s for s in ss.values()if s.key[1]=='hot'),key=lambda s:s.key);groups=[tuple(chosen[i:i+3])for i in range(0,len(chosen),3)];assert all(len(p)==3 for p in groups)
        changed={s.key for s in chosen};kept=[p for p in old if all(s.key not in changed for s in p.slots)]
    else:
        # New context has no local neighbors. Choose two smallest old structural
        # masks within the same allowed domain; concrete mixed-context page.
        candidates=sorted((s for s in ss.values()if s.key[1]!='new-context'),key=lambda s:(s.mask.bit_count(),s.key))[:2];fresh=[s for s in ss.values()if s.key[1]=='new-context'];chosen=sorted(candidates+fresh,key=lambda s:s.key);groups=[tuple(chosen)];changed={s.key for s in chosen};kept=[p for p in old if all(s.key not in changed for s in p.slots)]
    pages=list(kept)
    for group in groups:
        width=512 if case!='global'else 256;p=CompactPage.capture(g.owner,group,width,g.policy.seed,'hybrid');require_=p is not None
        if not require_:raise ValueError('concrete structural layout codec refused')
        pages.append(p)
    pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)));m=CompactM.assemble(g.owner,g.policy,d.epoch,pages,None,dict(source_checks=sum(map(len,groups)),structural_cost=sum(raw_cost(p.slots,p.width,p.geo)for p in pages)))
    return m

def run(seed,n,regime,case):
    arms={};initial={};cap=raw=None;source=None;root=None;t=perf_counter()
    modes=MODES+('bridge',)if seed in (22729,22731)else MODES
    for mode in modes:
        bt=perf_counter();g,states,places,hot,new,raw0,wire=setup(mode,seed,n,regime,case,raw,cap)
        if raw is None:raw=raw0;cap=wire+(8192 if case=='local'else 24576 if case=='context'else 32768);g.combined_budget=cap
        arms[mode]=g;initial[mode]=dict(build_ms=(perf_counter()-bt)*1e3,wire=wire,raw=sum(raw_cost(p.slots,p.width,p.geo)for p in g.issued.pages if p.geo!='flat'),pages=len(g.issued.pages))
        assert g.combined_budget==cap and g.policy.layout_budget==raw
        if source is None:source=g.owner.dumps();root=g.issued.source_seal
        else:assert g.owner.dumps()==source and g.issued.source_seal==root
        print(seed,case,mode,'setup',round(initial[mode]['build_ms']),wire,raw,cap,flush=True)
    outcomes={};source=None;root=None;keys=tuple(key(w,p)for w,p in places.items())+(key(new[0],('lab','absent',7)),)
    for mode,g in arms.items():
        old=g.issued;ops=tuple(Write(report('obs-'+w,'blue',w,states[w],place=places[w]),None)for w in new);t0=perf_counter();d=g.commit(g.prepare(old,ops));commit_ms=(perf_counter()-t0)*1e3;assert not old.current()
        if source is None:source=g.owner.dumps();root=d.source_seal
        else:assert g.owner.dumps()==source and d.source_seal==root
        expected=records(d.root);old_unchanged={id(p):p.seal for p in old.pages if all(s.key in expected and tuple(expected[s.key])==(hex(s.mask),s.proof)for s in p.slots)};normal=None;recovery=None;candidate=None;need=None;status='pending';reason=None;nt=perf_counter()
        try:
            if mode=='concrete':candidate=concrete(g,d,hot,new,case)
            else:candidate=g.build_candidate(d)
            need=combined_cost(candidate,g.incidence,d.root)['combined'];issued=g.issue(candidate,d);status='issued'
        except (ValueError,TypeError,OverflowError)as exc:reason=str(exc);assert g.pending is d and not old.current()and old.read_batch((key(new[0],places[new[0]]),))[0][1]is None
        normal=dict(status=status,reason=reason,ms=(perf_counter()-nt)*1e3,combined_need=need)
        if status=='pending'and mode in ('context','triple','staged','bridge'):
            rt=perf_counter()
            if mode in ('staged','bridge'):recovery=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('local','context','global'),policy=RecoveryPolicy(domain_bridge=mode=='bridge'))
            elif mode=='triple':
                change=g.recover_explicit(d,expected_cap=cap,expected_raw_cap=raw);recovery=dict(status='issued'if change.status=='source_and_memory_current'else'pending',frame=asdict(change),elapsed_ms=(perf_counter()-rt)*1e3)
            else:
                try:candidate=g.build_candidate(d,rebuild=True);need=combined_cost(candidate,g.incidence,d.root)['combined'];g.issue(candidate,d,budget=cap);recovery=dict(status='issued',combined_need=need,elapsed_ms=(perf_counter()-rt)*1e3)
                except ValueError as exc:recovery=dict(status='pending',reason=str(exc),combined_need=need,elapsed_ms=(perf_counter()-rt)*1e3)
            if recovery['status']=='issued':status='issued'
        row=dict(status=status,normal=normal,recovery=recovery,commit_ms=commit_ms,source_root=d.source_seal,epoch=d.epoch,old_unchanged=len(old_unchanged),raw_cap=raw,combined_cap=cap)
        if status=='issued':
            assert g.issued.current()and g.issued.source_seal==root and g.allocation()['combined']<=cap;ids={id(p)for p in g.issued.pages};truth={k:factual(g.owner,_probe(k)).paired for k in keys if factual(g.owner,_probe(k)).paired.rows};p=q=0
            for i in range(0,len(keys),32):x,y=check(keys[i:i+32],g.issued.read_batch(keys[i:i+32]),truth);p+=x;q+=y
            row.update(positive=p,negative=q,reused=sum(x in ids for x in old_unchanged),combined=g.allocation()['combined'],raw=sum(raw_cost(p.slots,p.width,p.geo)for p in g.issued.pages if p.geo!='flat'),pages=len(g.issued.pages),metrics=dict(g.issued.metrics))
        else:assert g.pending is d and not old.current()and g.combined_budget==cap and g.policy.layout_budget==raw
        outcomes[mode]=row;print(seed,case,mode,status,round(normal['ms'],1),recovery and (recovery['status'],recovery.get('stage'),round(recovery['elapsed_ms'],1)),row.get('reused'),flush=True)
    return dict(seed=seed,n=n,regime=regime,case=case,raw_cap=raw,combined_cap=cap,initial=initial,rows=outcomes,elapsed_s=perf_counter()-t)
if __name__=='__main__':
    args=CASES[int(sys.argv[1])];r=run(*args);Path(__file__).with_name(f'case_{r["seed"]}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')

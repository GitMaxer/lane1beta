"""Fresh matched explicit source metadata raw vs packed; larger source cap.
No probabilistic membership. Current source and numeric M common.
"""
from pathlib import Path
import json,time,numpy as np,tracemalloc
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops,target_ops
from ..purple_shared_law_jan01.exchange import issue as baseline
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .enrollment import Law,initial_roster
from .packed import PackedLaw
from .exchange import issue,verify

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep,fit,cal):
    w=World(seed);ss=w.held[:16];extras=w.fit[fit:fit+2] or w.held[16:18]
    o=KnowledgeBody('packed-enrollment-'+str(seed),sorted({i for s in w.fit[:fit]+extras+w.cal[:cal]+ss for i in s.ids}),SCHEMA,deep_limit=4096)
    w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');PersistentAtlas.attach(o)
    g=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation=rep,locality='direct'if rep=='flat'else'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19),100000000);obs=Observer(g)
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'actual source feature17')
    members=initial_roster(obs,17);raw=None;raw_failure=None
    try:raw,rt=timed(lambda:Law.from_global(obs,global_law,members))
    except ValueError as exc:
        require('metadata construction cap'in str(exc),'unexpected raw comparison failure');raw_failure=str(exc);rt=None
    # Retained cap vs full transient Python-traced allocation explicitly distinct.
    tracemalloc.start();base=tracemalloc.get_traced_memory()[0];p,pt=timed(lambda:PackedLaw.from_global(obs,global_law,members));_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    require(raw is None or raw.digest==p.digest,'same exact selected proof packing')
    if fit==480:require(raw is None,'strong raw retained cap not actually hit')
    if fit==224:require(raw is not None,'raw matched control required')
    qs=tuple((request(s),17)for s in ss);prior=None;rows=[]
    def step(name,exp,change=None,partial=None):
        nonlocal prior
        a,ms=timed(lambda:issue(obs,p,qs));ok,vm=timed(lambda:verify(a,obs,p,qs));require(ok,'actual packed current proof receiver')
        x=json.loads(a);r=x['results'];n=sum(y['result']['status']=='hypothesis'for y in r);require(n==exp,'expected actual scoped count')
        if raw is not None:
            b,rm=timed(lambda:issue(obs,raw,qs));require(a==b,'raw/packed exact complete source frame parity')
        else:rm=None
        if global_law.current():
            b=json.loads(baseline(obs,global_law,qs))['results']
            for y,z in zip(r,b,strict=True):
                require(y['result']['status']==z['result']['status'] and y['result']['weights']==z['result']['weights'] and y['result']['source_pins']==z['result']['source_pins'],'same operator global source exact')
        if partial is not None:require(r[0]['result']['status']==partial,'actual target/tombstone precedence')
        err=max([float(np.max(np.abs(np.asarray(y['result']['weights'])-s.states[3][17])))for s,y in zip(ss,r,strict=True)if y['result']['status']=='hypothesis']or[0.])
        require(err<1e-6,'held independent field numerical error')
        rows.append(dict(phase=name,state=g._state(),hypotheses=n,status=[y['result']['status']for y in r],max_error=err,raw_current=raw.current()if raw else None,packed_current=p.current(),global_current=global_law.current(),raw_ms=rm,packed_ms=ms,verify_ms=vm,packed_audit=p.audit()if p.source_current()else None,raw_audit=raw.audit()if raw and raw.source_current()else None,mutation=change))
        print(seed,rep,name,n,flush=True);Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');prior=a
    def mutate(ops):
        before=o._atlas._state;n=len(o._journal);change=obs.write(tuple(ops));a,pm=timed(lambda:p.advance(before,g.transition))
        if raw is not None:b,rm=timed(lambda:raw.advance(before,g.transition));require(a['status']==b['status'],'raw/packed transition disposition')
        else:rm=None
        require(len(o._journal)-n==len(ops),'source actually mutated once')
        if prior is not None:require(not verify(prior,obs,p,qs),'stale source cut')
        return dict(native_source_mutations=len(ops),status=change[0].status,packed=a,packed_ms=pm,raw_ms=rm)
    step('initial',0)
    for i in range(0,len(ss),8):mutate(tuple(op for s in ss[i:i+8]for op in prefix_ops(s)))
    step('prefix',16)
    s=ss[0];z=mutate(target_ops(s,states={17:s.states[3][17]}))
    step('partial_target',15,z,partial='observed_fact')
    z=mutate(tuple(Revoke(_receipt(pin))for pin,r in o._active.values() if r.event==s.tag+'-event-2'));step('target_revoke',15,z,partial='revoked_disputed_or_unknown_exception')
    z=mutate(tuple(revision(w.fit[0],1,0,.2,restore=True)));step('selected_revision',0,z)
    p=p.requalify()
    if raw is not None:raw=raw.requalify()
    step('explicit_requalify',15)
    s=w.fit[1];pred='prep-'+str((int(s.before_pred.split('-')[1])+1)%4)
    ops=tuple(Write(paired('temporary-alternate-prep','alternate-'+x,s.partition,s.ids[0],pred,s.ids[1],s.states[0],s.states[1],place=('lab',s.context,s.time-2)),None)for x in ('red','blue'))
    replica=KnowledgeBody.loads(o.dumps());receipts=tuple(replica.write(x.packet,expected_prior=None).receipt for x in ops);del replica
    before=g._state();z=mutate(ops+tuple(Revoke(x)for x in receipts));require(g._state()[1:]==before[1:]and p.retired,'alternate chronology actual same-M ABA')
    step('chronology_ABA',0,z);p=p.requalify()
    if raw is not None:raw=raw.requalify()
    step('ABA_requalify',15)
    g.combined_budget=g.allocation()['combined'];z=mutate(prefix_ops(extras[0]));require(z['status']=='source_committed_memory_pending'and p.source_current()and not p.current(),'actual pending source independent scope')
    step('pending',0,z);n=len(o._journal);obs.body.resume(budget=100000000);obs.sync();require(len(o._journal)==n,'source resume replay')
    step('resume',15)
    return dict(seed=seed,rep=rep,fit=fit,cal=cal,held=16,raw_initial_ms=rt,raw_cap_refusal=raw_failure,packed_initial_ms=pt,traced_build_peak=max(0,peak-base),source_heap=heap(obs),rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];fit=int(sys.argv[3]);cal=int(sys.argv[4]);v=run(seed,rep,fit,cal);Path('packed_'+str(seed)+'.json').write_text(json.dumps(v,indent=2)+'\n')

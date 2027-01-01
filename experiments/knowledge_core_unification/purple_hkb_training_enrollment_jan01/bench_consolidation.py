"""Actual source candidate consolidation with independent old/new guard.
Novel typed context observed in M, no automatic Theta admission.
"""
from pathlib import Path
from dataclasses import replace
import time,json,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt,_id
from ..hkb.bound_world import paired
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .enrollment import initial_roster
from .packed import PackedLaw
from .exchange import issue,verify
from .consolidation import Guard,Manager

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def ops(s,prefix):
    return tuple(Write(paired(s.tag+'-event-'+str(j),prefix+'-'+z,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j)),None)
                 for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred))for z in ('red','blue'))
def member(s):return _id('lab',s.tag+'-event-2')
def make(o,seed,rep):
    PersistentAtlas.attach(o);return Observer(PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation=rep,locality='direct'if rep=='flat'else'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19),100000000))
def run(seed,rep):
    w=World(seed);oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64]
    newfit=[s for s in w.fit if s.cell[0]==3];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    good=newfit[:40];bad=[]
    for s in newfit[40:80]:
        x=np.asarray(s.states[2][17]);v=dict(s.states[3]);v[17]=tuple(map(float,.05*x+.95*np.roll(x,1)))
        bad.append(replace(s,states=(*s.states[:3],v)))
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3]
    go,gn=older[:24],newer[:16];held_old,held_new=older[24:40],newer[16:32]
    require(tuple(map(len,(oldfit,oldcal,good,bad,newcal,go,gn,held_old,held_new)))==(160,64,40,40,24,24,16,16,16),'predeclared sufficient actual source coordinates')
    train_members=oldfit+oldcal+good+bad+newcal+held_old+held_new;guard_members=go+gn
    o=KnowledgeBody('consolidation-'+str(seed),sorted({i for s in train_members for i in s.ids}),SCHEMA,deep_limit=4096)
    w.install(o,oldfit,(0,1,2),'old-fit');w.install(o,oldcal,(0,1,2),'old-cal');obs=make(o,seed,rep);g=obs.body
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'old actual source feature17')
    law=PackedLaw.from_global(obs,global_law,initial_roster(obs,17));require(3 not in law.selection.support[0],'new typed context not in old training')
    old=law;m=Manager(law)
    gowner=KnowledgeBody('independent-guard-'+str(seed),sorted({i for s in guard_members for i in s.ids}),SCHEMA,deep_limit=4096)
    w.install(gowner,go,(0,1,2),'guard-old');w.install(gowner,gn,(0,1,2),'guard-new');gobs=make(gowner,seed+1,'flat')
    def guards():return Guard.make(gobs,tuple(sorted(map(member,go))),17),Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    gof,gnf=guards();samples=held_old+held_new;qs=tuple((request(s),17)for s in samples);rows=[];prior=None
    def read(name,expected,extra=None):
        nonlocal prior
        raw,t=timed(lambda:issue(obs,m.law,qs));ok,vt=timed(lambda:verify(raw,obs,m.law,qs));require(ok,'actual current source read verifier');r=json.loads(raw)['results']
        a=sum(z['result']['status']=='hypothesis'for z in r[:16]);b=sum(z['result']['status']=='hypothesis'for z in r[16:])
        require((a,b)==expected,'old/new held expected')
        err=max([float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))for s,z in zip(samples,r,strict=True)if z['result']['status']=='hypothesis']or[0])
        require(err<1e-6,'actual independent held field')
        rows.append(dict(phase=name,state=g._state(),old=a,new=b,max_error=err,law_digest=m.law.digest,source_current=m.law.source_current(),issue_ms=t,verify_ms=vt,extra=extra))
        print(seed,rep,name,a,b,flush=True);Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');prior=raw
    def write(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            before=o._atlas._state;n=len(o._journal);batch=seq[i:i+60];obs.write(batch);z=m.law.advance(before,g.transition);require(len(o._journal)-n==len(batch) and m.law.current()and z['status']=='same_enrolled_law','unrelated actual source acquisition must preserve old enrollment')
    write(op for s in samples for op in prefix_ops(s));read('old_support', (16,0))
    write(op for s in good for op in ops(s,'new-good-fit'));write(op for s in bad for op in ops(s,'new-bad-fit'));write(op for s in newcal for op in ops(s,'new-cal'))
    require(m.law is old and not global_law.current(),'actual experience committed, old enrolled access not implicitly changed')
    read('new_actual_facts_unenrolled',(16,0))
    def members(xs):return tuple(sorted(old.members+tuple(map(member,xs))+tuple(map(member,newcal))))
    b,t=timed(lambda:m.propose(members(bad),gof,gnf,seed+1,fit_budget=40,cal_budget=24));require(not b.admissible and m.law is old and old.current(),'incompatible candidate must not replace prior')
    try:m.commit(b)
    except ValueError:pass
    else:raise ValueError('bad candidate committed')
    require(factual(o,_probe(request(bad[0]).target)).evidence.status=='observed','rejected operator did not erase actual M fact')
    read('bad_candidate_refused',(16,0),dict(propose_ms=t,metrics=b.metrics))
    q,t=timed(lambda:m.propose(members(good),gof,gnf,seed+2,fit_budget=40,cal_budget=24));require(q.admissible and m.law is old and old.current(),'compatible candidate guarded, not committed yet')
    read('good_candidate_pending',(16,0),dict(propose_ms=t,metrics=q.metrics))
    # Actual independent guard provenance revision, no change to training M.
    before=o.dumps();sg=gn[0];gobs.write(tuple(Write(paired(sg.tag+'-event-2','guard-new-'+z,sg.partition,sg.ids[2],sg.target_pred,sg.ids[3],sg.states[2],sg.states[3],place=('lab',sg.context,sg.time),revision=1),0)for z in ('red','blue')))
    require(not gnf.current()and o.dumps()==before,'guard source changes independently')
    try:m.commit(q)
    except ValueError:pass
    else:raise ValueError('old guard proposal committed')
    require(m.law is old and old.current(),'old retained after stale guard proposal')
    read('stale_guard_refused',(16,0))
    gof,gnf=guards();q,t=timed(lambda:m.propose(members(good),gof,gnf,seed+2,fit_budget=40,cal_budget=24));require(q.admissible,'fresh actual guard confirmation')
    n=len(o._journal);(new,metrics),ct=timed(lambda:m.commit(q));require(new is m.law and old.retired and new.current()and len(o._journal)==n,'explicit protected access commit no source replay')
    read('explicit_consolidation_commit',(16,16),dict(propose_ms=t,commit_ms=ct,metrics=metrics,selected_fit=new.selection.fit_count,selected_cal=new.selection.cal_count))
    # Actual selected withdrawal invalidates access; no guessed old fallback.
    s=good[0];before=o._atlas._state;rv=tuple(Revoke(_receipt(pin))for pin,r in o._active.values() if r.event==s.tag+'-event-2');obs.write(rv);z=new.advance(before,g.transition);require(new.retired and not new.current(),'actual selected new evidence revoke retires current model')
    read('selected_evidence_revoked',(0,0),z)
    return dict(seed=seed,rep=rep,fit_old=160,cal_old=64,new_fit_budget=40,new_cal_budget=24,old_guard=24,new_guard=16,held_old=16,held_new=16,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('consolidation_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')

"""Actual guarded new branch, exact scope-projected numerical access.
Same source, same original new operator, independently declared domain proof.
"""
from pathlib import Path
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import spec_bytes
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from .enrollment import initial_roster
from .packed import PackedLaw
from .consolidation import Guard
from .branch_bank import BranchManager,Bank
from .projected_law import ProjectedLaw
from .exchange import issue as law_issue
from .bench_consolidation import ops,member,make

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    w=World(seed);oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64];good=[s for s in w.fit if s.cell[0]==3][:40];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3];go,gn=older[:24],newer[:16];h0,h1=older[24:40],newer[16:32]
    require(tuple(map(len,(oldfit,oldcal,good,newcal,go,gn,h0,h1)))==(160,64,40,24,24,16,16,16),'predeclared metadata actual support')
    o=KnowledgeBody('projected-law-'+str(seed),sorted({i for s in oldfit+oldcal+good+newcal+h0+h1 for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,oldfit,(0,1,2),'old-fit');w.install(o,oldcal,(0,1,2),'old-cal');obs=make(o,seed,rep);g=obs.body
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'old actual source operator')
    old=PackedLaw.from_global(obs,global_law,initial_roster(obs,17));require(3 not in old.selection.support[0],'new scope absent in old')
    guard=KnowledgeBody('projection-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,go,(0,1,2),'guard-old');w.install(guard,gn,(0,1,2),'guard-new');gobs=make(guard,seed+1,'flat');og=Guard.make(gobs,tuple(sorted(map(member,go))),17);ng=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    ss=h0+h1;qs=tuple((request(s),17)for s in ss);q0=qs[:16]
    def write_old(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            before=o._atlas._state;n=len(o._journal);batch=seq[i:i+60];obs.write(batch);z=old.advance(before,g.transition);require(len(o._journal)-n==len(batch) and old.current(),'unrelated actual evidence')
    write_old(op for s in ss for op in prefix_ops(s));write_old(op for s in good for op in ops(s,'new-good-fit'));write_old(op for s in newcal for op in ops(s,'new-cal'))
    m=BranchManager(old);candidate=m.propose(tuple(sorted(old.members+tuple(map(member,good))+tuple(map(member,newcal)))),og,ng,seed+1,fit_budget=40,cal_budget=24);require(candidate.admissible,'actual independent guard')
    raw_bank,metrics=m.commit_branch(candidate,axis=0,categories=(3,));raw=raw_bank.new
    support=((3,),)+raw.selection.support[1:]
    projected,qual=timed(lambda:ProjectedLaw.from_packed(raw,support));p_bank=Bank(old,projected,0,(3,))
    require(raw.current()and projected.current()and projected.spec.audit()==np.prod([len(x)for x in support]),'exact whole declared scope')
    require(all(x['result']['status']=='outside_declared_projection_scope'for x in json.loads(law_issue(obs,projected,q0))['results']),'no global projection extrapolation')
    rows=[];prior=None
    def model_heap(v):return heap(v,{id(v.observer),id(v.selection),id(v.source)})
    def step(name,exp,change=None):
        nonlocal prior
        a,am=timed(lambda:raw_bank.exchange(qs));b,bm=timed(lambda:p_bank.exchange(qs));require(raw_bank.verify(a,qs)and p_bank.verify(b,qs),'actual full raw/proj receiver')
        x=json.loads(a)['results'];y=json.loads(b)['results'];require(x[:16]==y[:16],'exact shared old model result')
        h=tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in (x[:16],x[16:],y[:16],y[16:]))
        require(h==exp,'expected actual scoped hypothesis counts')
        err=0.
        for s,u,v in zip(ss[16:],x[16:],y[16:],strict=True):
            require(u['result']['status']==v['result']['status'],'raw/proj refusal parity')
            if u['result']['status']=='hypothesis':
                r0=dict(u['result']);r1=dict(v['result']);r0.pop('cal_residual');r1.pop('cal_residual');require(r0==r1,'same actual scope exact numeric/source result')
                err=max(err,float(np.max(np.abs(np.asarray(r1['weights'])-s.states[3][17]))))
        require(err<1e-6,'held independent field')
        rows.append(dict(phase=name,state=g._state(),hypotheses=h,max_error=err,raw_ms=am,projected_ms=bm,raw_model_bytes=spec_bytes(raw.spec),projected_model_bytes=spec_bytes(projected.spec),raw_operator_graph=model_heap(raw),projected_operator_graph=model_heap(projected),raw_bank_bytes=spec_bytes(old.spec)+spec_bytes(raw.spec),projected_bank_bytes=spec_bytes(old.spec)+spec_bytes(projected.spec),mutation=change))
        prior=(a,b);Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,h,rows[-1]['raw_bank_bytes'],rows[-1]['projected_bank_bytes'],flush=True)
    def write(ops):
        before=o._atlas._state;n=len(o._journal);z=obs.write(tuple(ops));a=old.advance(before,g.transition);b=raw.advance(before,g.transition);c=projected.advance(before,g.transition);require(len(o._journal)-n==len(ops),'one actual source CAS')
        if prior is not None:require(not raw_bank.verify(prior[0],qs)and not p_bank.verify(prior[1],qs),'stale current scope proof')
        return dict(old=a,raw=b,projected=c,source_status=z[0].status,mutations=len(ops))
    step('initial_exact_scoped_projection',(16,16,16,16),dict(guard=metrics,qualification_ms=qual))
    s=good[0];z=write(tuple(Revoke(_receipt(p))for p,r in o._active.values() if r.event==s.tag+'-event-2'));require(old.current()and raw.retired and projected.retired,'selected projected source revoke')
    step('new_source_revoked',(16,0,16,0),z)
    z=write(tuple(Write(paired(s.tag+'-event-2','new-good-fit-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for x in ('red','blue')))
    step('new_source_restored_no_auto',(16,0,16,0),z);raw_bank.confirm_new();p_bank.confirm_new();raw=raw_bank.new;projected=p_bank.new
    step('explicit_new_projected_requalification',(16,16,16,16))
    return dict(seed=seed,rep=rep,fit_old=160,cal_old=64,new_fit=40,new_cal=24,old_guard=24,new_guard=16,held_old=16,held_new=16,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('projected_law_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')

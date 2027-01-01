"""Actual observed fit candidate pool, no guard/held for selector.
Equal 40-cell enrollment budget, actual fit/cal plus independent guards.
"""
from pathlib import Path
from dataclasses import replace
import time,json,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .enrollment import initial_roster
from .packed import PackedLaw
from .consolidation import Guard
from .branch_bank import BranchManager
from .exchange import issue as law_issue
from .bench_consolidation import ops,member,make
from .selection import actual_pool,propose

def run(seed,rep,mode):
    require(mode in ("dominant_wrong","near_regime"),"predeclared stress mode")
    w=World(seed);oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64]
    newfit=[s for s in w.fit if s.cell[0]==3];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    good_n=30 if mode=='dominant_wrong' else 40;good=newfit[:good_n];bad=[]
    for s in newfit[good_n:80]:
        x=np.asarray(s.states[2][17]);q=np.asarray(s.states[3][17]);d=np.roll(x,1)-x
        original=float(np.dot(q-x,d)/np.dot(d,d))
        # External synthetic source author, not selector. In coherent tie
        # alternate latent law has distinct constant shift and equal budget.
        # Both sets are independently actually registered source facts.
        alt=np.clip(original+(.2 if mode=='dominant_wrong'else .004),.02,.98)
        v=dict(s.states[3]);v[17]=tuple(map(float,(1-alt)*x+alt*np.roll(x,1)));bad.append(replace(s,states=(*s.states[:3],v)))
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3];go,gn=older[:24],newer[:16];h0,h1=older[24:40],newer[16:32]
    require(tuple(map(len,(oldfit,oldcal,good,bad,newcal,go,gn,h0,h1)))==(160,64,good_n,80-good_n,24,24,16,16,16),'predeclared metadata capacity')
    allsamples=oldfit+oldcal+good+bad+newcal+h0+h1
    o=KnowledgeBody('selector-source-'+str(seed),sorted({i for s in allsamples for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,oldfit,(0,1,2),'old-fit');w.install(o,oldcal,(0,1,2),'old-cal');obs=make(o,seed,rep);g=obs.body
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'old actual source operator')
    old=PackedLaw.from_global(obs,global_law,initial_roster(obs,17));require(3 not in old.selection.support[0],'new scope absent in old operator')
    guard=KnowledgeBody('selector-independent-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,go,(0,1,2),'guard-old');w.install(guard,gn,(0,1,2),'guard-new');gobs=make(guard,seed+1,'flat')
    og=Guard.make(gobs,tuple(sorted(map(member,go))),17);ng=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    samples=h0+h1;qs=tuple((request(s),17)for s in samples)
    def write(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            before=o._atlas._state;n=len(o._journal);batch=seq[i:i+60];obs.write(batch);z=old.advance(before,g.transition);require(len(o._journal)-n==len(batch) and old.current()and z['status']=='same_enrolled_law','unrelated source enrollment continuity')
    write(op for s in samples for op in prefix_ops(s));write(op for s in good for op in ops(s,'source-regime-A'));write(op for s in bad for op in ops(s,'source-regime-B'));write(op for s in newcal for op in ops(s,'new-cal'))
    pool=actual_pool(old,tuple(sorted(map(member,good+bad))),axis=0,categories=(3,));truth_good=set(map(member,good)) # evaluation only after policy outputs
    arms=[]
    # Locked policy choices before any independent guard/model re-evaluation.
    choices={}
    for policy in ('uniform','structural','high_residual','consensus','all'):
        budget=80 if policy=='all' else 40
        t=time.perf_counter();xs,meta=propose(pool,budget,policy,seed=seed+77);choices[policy]=(xs,meta,(time.perf_counter()-t)*1000,budget)
    choices['authored_upper_bound']=(tuple(sorted(truth_good)),dict(status='author_label_upper_bound_not_operational_smaller_if_needed'),None,good_n)
    choices['consensus_strict_precision']=(choices['consensus'][0],dict(choices['consensus'][1])|{'independent_guard_requested_precision':1e-4},choices['consensus'][2],40)
    choices['high_residual_strict_precision']=(choices['high_residual'][0],dict(choices['high_residual'][1])|{'independent_guard_requested_precision':1e-4},choices['high_residual'][2],40)
    for name,(xs,meta,select_ms,budget)in choices.items():
        manager=BranchManager(old);before=o.dumps();p=None;bank=None;metrics=None;train_ms=None
        if xs:
            t=time.perf_counter();p=manager.propose(tuple(sorted(old.members+xs+tuple(map(member,newcal)))),og,ng,seed+1,fit_budget=budget,cal_budget=24);train_ms=(time.perf_counter()-t)*1000
            metrics=p.metrics
            if p.admissible and (not name.endswith('_strict_precision') or p.metrics['new_candidate']['max']<=1e-4):bank,_=manager.commit_branch(p,axis=0,categories=(3,))
        if bank is None:raw=json.loads(law_issue(obs,old,qs))['results']
        else:
            body=bank.exchange(qs);require(bank.verify(body,qs),'actual same source exact branch receiver');raw=json.loads(body)['results']
        require(old.current()and o.dumps()==before,'candidate never mutates prior factual source or previously admitted old model')
        a=sum(z['result']['status']=='hypothesis'for z in raw[:16]);b=sum(z['result']['status']=='hypothesis'for z in raw[16:]);require(a==16,'old source retained')
        err=max([float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))for s,z in zip(samples,raw,strict=True)if z['result']['status']=='hypothesis']or[0])
        old_err=max([float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))for s,z in zip(samples[:16],raw[:16],strict=True)if z['result']['status']=='hypothesis']or[0.]);require(old_err<1e-6,'held old independent actual field correct')
        row=dict(policy=name,selected=len(xs),budget=budget,author_good_count=len(set(xs)&truth_good),meta=meta,select_ms=select_ms,train_ms=train_ms,admitted=bank is not None,guard=metrics,old=a,new=b,max_error=err)
        arms.append(row);Path('partial_'+str(seed)+'.json').write_text(json.dumps(arms,indent=2)+'\n');print(seed,rep,mode,name,row['selected'],row['author_good_count'],a,b,err,meta,flush=True)
    return dict(seed=seed,rep=rep,stress=mode,oldfit=160,oldcal=64,pool=80,good_arm=good_n,alternate_arm=80-good_n,newcal=24,guard_old=24,guard_new=16,held_old=16,held_new=16,arms=arms)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];mode=sys.argv[3];r=run(seed,rep,mode);Path('selector_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')

"""Independent actual context conjunction, two regimes: simple merged-expressible
and conditional high-order new law. Held truth is separate actual receipt owner.
No held labels used in independent source fitting, guard or branch selection.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify,alpha_of
from ..purple_hkb_deep_law_jan01.models import select,spec_bytes
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .enrollment import selected,PACK_BUILD_WORKSPACE
from .packed import PackedLaw
from .consolidation import Guard,evaluate
from .region_bank import Region,RegionBank
from .exchange import issue as law_issue
from .bench_consolidation import ops,member,make

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep,mode):
    w=World(seed);r=Region(((0,(2,3)),(1,(2,3))));require(mode in ('simple','high_order'),'declared authored regime')
    def authored(s):
        if not r.contains(s.cell):return s
        x=np.asarray(s.states[2][17]);a=alpha_of(x,s.states[3][17]);require(a is not None,'authored baseline field');delta=.06 if mode=='simple'else .065*(1 if s.cell[2]%2==0 else -1)*(1 if s.cell[4]in(0,1)else -1);z=a+delta;require(0<z<1,'authored bounded field');v=dict(s.states[3]);v[17]=tuple(map(float,(1-z)*x+z*np.roll(x,1)));return replace(s,states=(*s.states[:3],v))
    fit=list(map(authored,w.fit));cal=list(map(authored,w.cal));held=list(map(authored,w.held));oldfit=[s for s in fit if not r.contains(s.cell)];newfit=[s for s in fit if r.contains(s.cell)];oldcal=[s for s in cal if not r.contains(s.cell)];newcal=[s for s in cal if r.contains(s.cell)];ho=[s for s in held if not r.contains(s.cell)];hn=[s for s in held if r.contains(s.cell)]
    go,gn,h0,h1=ho[:24],hn[:16],ho[24:40],hn[16:32];require(len(h0)==len(h1)==16 and len(newfit)>=70 and len(newcal)>=24,'locked metadata support before any fitting')
    ss=h0+h1;source=KnowledgeBody('region-'+str(seed),sorted({i for s in fit+cal+ss for i in s.ids}),SCHEMA,deep_limit=4096);w.install(source,oldfit,(0,1,2),'old-fit');w.install(source,oldcal,(0,1,2),'old-cal');obs=make(source,seed,rep);g=obs.body
    def fit_scope(xs,ys,family='rule'):
        m=tuple(sorted(map(member,xs+ys)));q,d=selected(obs,17,m,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);x,y=d['fit'];a,b=d['validate'];s,p=select(family,x,y,a,b,seed,byte_cap=4096);return m,q,s,p
    om,oq,os,orp=fit_scope(oldfit,oldcal);require(os is not None and orp['admitted'],'actual prior exact-enough old source law');old=PackedLaw._build(obs,17,om,os);require(all(len(x)==n for x,n in zip(old.selection.support,(4,4,4,4,4,2),strict=True)),'old covers all marginal axes including new')
    guard=KnowledgeBody('region-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,go,(0,1,2),'guard-old');w.install(guard,gn,(0,1,2),'guard-new');gobs=make(guard,seed+1,'flat');og=Guard.make(gobs,tuple(sorted(map(member,go))),17);ng=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    truth=KnowledgeBody('region-held-truth-'+str(seed),sorted({i for s in ss for i in s.ids}),SCHEMA,deep_limit=4096);w.install(truth,ss,(2,),'independent-held-target');truth_rows=[]
    for s in ss:
        q=qualify(truth,member(s));require(q is not None and 17 in q.after,'actual independent target receipt');truth_rows.append(np.asarray(q.after[17][1]))
    def unrelated(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            prev=source._atlas._state;n=len(source._journal);batch=seq[i:i+60];obs.write(batch);z=old.advance(prev,g.transition);require(len(source._journal)-n==len(batch)and old.current(),'unrelated real source acquisition')
    unrelated(op for s in ss for op in prefix_ops(s));qs=tuple((request(s),17)for s in ss);x=json.loads(law_issue(obs,old,qs))['results'];require(all(z['result']['status']=='hypothesis'for z in x),'old marginal support alone cannot separate new conjunction')
    pre=np.array([np.max(np.abs(np.asarray(z['result']['weights'])-y))for z,y in zip(x,truth_rows,strict=True)]);require(np.max(pre[:16])<1e-6 and np.min(pre[16:])>1e-3,'actual old out-of-region extrapolation failure demonstrated without held selection')
    unrelated(op for s in newfit for op in ops(s,'new-fit'));unrelated(op for s in newcal for op in ops(s,'new-cal'))
    nm,nq,ns,nrp=fit_scope(newfit,newcal);require(ns is not None and nrp['admitted'],'separate current new source law');new=PackedLaw._build(obs,17,nm,ns);bank,metrics=RegionBank.admit(old,new,r,og,ng)
    controls={};merged=None
    # Same actual receipts and matched rule family; TT/CP strongest separate
    # optional extra-search controls, all individually same 4 KiB model cap.
    for family in ('rule','tt','cp'):
        mm,mq,ms,mrp=fit_scope(fit,cal,family)
        x,y,*_=og.panel(obs,mq);a,b,*_=ng.panel(obs,mq);gates=dict(old=evaluate(ms,mq.support,x,y)if ms is not None else None,new=evaluate(ms,mq.support,a,b)if ms is not None else None)
        ok=ms is not None and mrp['admitted']and gates['old']['qualified']and gates['new']['qualified'];d=dict(fit_report=mrp,guard=gates,admitted=bool(ok))
        if ok:
            z=PackedLaw._build(obs,17,mm,ms);v=json.loads(law_issue(obs,z,qs))['results'];er=[float(np.max(np.abs(np.asarray(t['result']['weights'])-y)))if t['result']['status']=='hypothesis'else None for t,y in zip(v,truth_rows,strict=True)];d['held_exact']=sum(a is not None and a<1e-6 for a in er);d['max_held']=max([a for a in er if a is not None],default=None);d['bytes']=spec_bytes(ms)
            if family=='rule':merged=z
        controls[family]=d
    rows=[];old_rows=None;prior=None
    def step(name,exp,change=None):
        nonlocal old_rows,prior
        raw,ms=timed(lambda:bank.exchange(qs));require(bank.verify(raw,qs),'actual full region receiver');x=json.loads(raw)['results'];counts=tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in (x[:16],x[16:]));require(counts==exp,'actual explicit region admission counts')
        require(all(z['selected_context']=='old'for z in x[:16])and all(z['selected_context']=='new'for z in x[16:]),'actual independent conjunction routing')
        er=[float(np.max(np.abs(np.asarray(t['result']['weights'])-y)))if t['result']['status']=='hypothesis'else None for t,y in zip(x,truth_rows,strict=True)];require(sum(e is not None and e<1e-6 for e in er)==sum(exp),'exact actual independently authored target field')
        if old_rows is None:old_rows=x[:16]
        else:require(x[:16]==old_rows,'exact earlier old region output/model/provenance unchanged')
        mc=None
        if merged is not None:
            v=json.loads(law_issue(obs,merged,qs))['results'];mc=tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in (v[:16],v[16:]))
        rows.append(dict(phase=name,state=g._state(),hypotheses=counts,exact=sum(e is not None and e<1e-6 for e in er),max_error=max(e for e in er if e is not None),merged_rule_hypotheses=mc,ms=ms,change=change));prior=raw;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,mode,name,counts,mc,flush=True)
    def write(batch):
        prev=source._atlas._state;n=len(source._journal);z=bank.write(batch);other=merged.advance(prev,g.transition)if merged is not None else None;require(len(source._journal)==n+len(batch)and not bank.verify(prior,qs),'one actual CAS and stale proof');return dict(branch=z,merged=other)
    step('explicit_context_conjunction',(16,16));s=newfit[0];z=write(tuple(Revoke(_receipt(p))for p,r0 in source._active.values() if r0.event==s.tag+'-event-2'));require(old.current()and bank.new.retired,'selected new-only evidence revocation');step('new_region_revoked',(16,0),z)
    z=write(tuple(Write(paired(s.tag+'-event-2','new-fit-'+j,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for j in ('red','blue')));require(old.current()and bank.new.retired,'actual source restore no automatic admission');step('new_region_restored_no_auto',(16,0),z);bank.confirm_new(ng);step('explicit_new_region_requalified',(16,16))
    return dict(seed=seed,rep=rep,mode=mode,fit_old=len(oldfit),cal_old=len(oldcal),fit_new=len(newfit),cal_new=len(newcal),held_old=16,held_new=16,guard_old=24,guard_new=16,pre_unguarded_old_exact=sum(pre[:16]<1e-6).item(),pre_unguarded_new_exact=sum(pre[16:]<1e-6).item(),pre_new_min_error=float(min(pre[16:])),guard=metrics,controls=controls,rows=rows)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2],sys.argv[3]),)if len(sys.argv)>1 else ((287751,'flat','simple'),(287753,'compact','high_order'))
    for seed,rep,mode in pairs:
        x=run(seed,rep,mode);Path('region_bank_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

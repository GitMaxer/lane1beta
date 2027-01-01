"""Actual explicit selected feature/scope checkpoint. An unrelated measured
new target does not expand old training enrollment through cold restart.
Retired selected source remains dormant until independent actual guard.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require,encode,decode
from ..hkb.body import KnowledgeBody,_receipt,_id
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,Request,addr,qualify,alpha_of
from ..purple_hkb_deep_law_jan01.models import spec_bytes
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_training_enrollment_jan01.bench_consolidation import make
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard
from .view import View
from .scoped import ScopedAccess,same_scope,update_scopes
from .delta import update as feature_delta
from .law import Law,issue
from .enrolled import EnrolledLaw,mask_for
from .dormant import DormantFeature
from .enrolled_checkpoint import capture,prepare,rebind_dormant,admit_dormant
from ..purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture
from ..purple_hkb_same_owner_tape_jan01.observer import Observer

def run(seed,rep):
    start=time.perf_counter();w=World(seed);scopes=('laboratory-A','laboratory-B');fit=w.fit[:160];cal=w.cal[:64];guard_s=w.held[:24];held=w.held[24:40]
    def authored(s,i,label=None,shift=None):
        tag=label or ('A'if i==0 else'B');st=tuple({17:x[17]}for x in s.states);x=np.asarray(st[2][17]);a=alpha_of(x,st[3][17]);z=a+(.06 if i==0 else-.06)if shift is None else a+shift;require(a is not None and 0<z<1,'authored bounded field');st=(*st[:3],{17:tuple(map(float,(1-z)*x+z*np.roll(x,1)))});return replace(s,tag=tag+'-'+s.tag,ids=tuple(tag+'-'+q for q in s.ids),states=st)
    sp=tuple(([authored(s,i)for s in fit],[authored(s,i)for s in cal],[authored(s,i)for s in guard_s],[authored(s,i)for s in held])for i in(0,1));extra=authored(fit[0],1,'B-conflict',.12);probe=replace(authored(fit[0],1,'B-conflict-probe'),partition='validate')
    def op(s,i,group,which=(0,1,2),revision=0):return tuple(Write(paired(s.tag+'-event-'+str(j),group+'-'+x,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=(scopes[i],s.context,s.time-2+j),revision=revision),None if revision==0 else revision-1)for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred))if j in which for x in ('red','blue'))
    def install(owner,ss,i,group,which=(0,1,2)):
        for s in ss:
            for z in op(s,i,group,which):owner.write(z.packet,expected_prior=z.expected_prior)
    def req(s,i):
        a=lambda j,p,l:addr((scopes[i],s.context,s.time-2+j),p,l)
        return Request(a(0,s.before_pred,s.ids[0]),a(1,s.middle_pred,s.ids[1]),a(2,s.target_pred,s.ids[2]),s.cell,s.tag)
    def mid(s,i):return _id(scopes[i],s.tag+'-event-2')
    all_s=sp[0][0]+sp[0][1]+sp[0][3]+sp[1][0]+sp[1][1]+sp[1][3]+[extra,probe];src=KnowledgeBody('scoped-cells-'+str(seed),sorted({j for s in all_s for j in s.ids}),SCHEMA,deep_limit=4096)
    for i,(f,c,_,_)in enumerate(sp):install(src,f,i,'fit'+str(i));install(src,c,i,'cal'+str(i))
    normal=make(src,seed,rep);g=normal.body;require(not normal.status().law_ready,'ordinary one-cell tape refuses different actual scopes');parent=View(g);fi=1;require(parent.stamps[fi].count==0 and len(parent.collisions[fi])==len(fit)+len(cal),'global cell view quarantines independent scope conflicts')
    views=tuple(ScopedAccess(parent,s)for s in scopes);guards=[];truth=[];laws=[];reports=[]
    for i,(f,c,gs,hs)in enumerate(sp):
        guard=KnowledgeBody('scoped-guard-'+str(seed)+'-'+str(i),sorted({j for s in gs for j in s.ids}),SCHEMA,deep_limit=4096);install(guard,gs,i,'independent-guard'+str(i));go=make(guard,seed+i+1,'flat');guards.append(Guard.make(go,tuple(sorted(mid(s,i)for s in gs)),17));l,p=Law.train(views[i],17,guards[i],'rule',seed);laws.append(EnrolledLaw(views[i],17,mask_for(views[i],17),l.spec,guards[i]));reports.append(p)
        tr=KnowledgeBody('scoped-held-'+str(seed)+'-'+str(i),sorted({j for s in hs for j in s.ids}),SCHEMA,deep_limit=4096);install(tr,hs,i,'independent-held-target'+str(i),(2,));ys=[]
        for s in hs:
            q=qualify(tr,mid(s,i));require(q is not None,'actual independent target receipt');ys.append(np.array(q.after[17][1]))
        truth.append(ys)
    require(sum(len(views[i].arrays(17)[0]['fit'][0])for i in(0,1))==320,'distinct actual same-cell scope rows both remain qualified');rows=[];qs=tuple(tuple((req(s,i),17)for s in sp[i][3])for i in(0,1))
    def write(batch):
        nonlocal parent,views,laws
        n=len(src._journal);change,state=normal.write(tuple(batch));require(len(src._journal)==n+len(batch),'one actual CAS');tr=g.transition;new=View(g);nv=tuple(ScopedAccess(new,s)for s in scopes)
        for i,l in enumerate(laws):
            if type(l)is DormantFeature:laws[i]=rebind_dormant(l,nv[i],tr)
            else:l.advance(nv[i],tr)
        require(len(src._journal)==n+len(batch),'scope view attempted another source operation');parent=new;views=nv
    for i in(0,1):
        for j in range(0,len(sp[i][3]),8):write(tuple(z for s in sp[i][3][j:j+8]for z in op(s,i,'held-prefix'+str(i),(0,1))))
    require(all(l.current()for l in laws),'actual independent held prefixes')
    old_stamp=laws[0].stamp;old_mask=laws[0].selection.cells.raw;sa=sp[0][3][0];write(op(sa,0,'actual-new-target-outside-enrollment',(2,)));require(laws[0].current()and laws[0].stamp==old_stamp and laws[1].current(),'actual new target does not change original explicit enrollment')
    def state(exp):
        rr=[json.loads(issue(views[i],laws[i],qs[i]))['results']for i in(0,1)];require(tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in rr)==(15,exp)and rr[0][0]['result']['status']=='observed_fact'and laws[0].selection.cells.raw==old_mask and laws[0].stamp==old_stamp,'actual selected scope access counts and unchanged mask')
        for i in(0,1):
            for z,y in zip(rr[i],truth[i],strict=True):
                if z['result']['status']in('hypothesis','observed_fact'):require(np.max(np.abs(np.asarray(z['result']['weights'])-y))<1e-6,'actual independent scoped target field')
        return rr
    def refuse(fn):
        try:fn()
        except (ValueError,TypeError,KeyError):return
        raise ValueError('unexpected unsafe cold admission')
    def restart(name,exp):
        nonlocal src,g,normal,parent,views,laws
        before=state(exp);t=time.perf_counter();sole=body_capture(g);c=capture(tuple(laws));capture_ms=(time.perf_counter()-t)*1000;require(c.raw.count(b'"journal":')==1,'one authoritative source journal');refuse(lambda:prepare(c.raw,expected_sha256='0'*64));t=time.perf_counter();p=prepare(c.raw,expected_sha256=c.sha256);prepare_ms=(time.perf_counter()-t)*1000;require(p.body.owner.dumps()==g.owner.dumps()and p.body._state()==g._state(),'exact actual source/M cold restoration')
        refuse(lambda:p.admit((guards[1],guards[0])));t=time.perf_counter();new,ls=p.admit((guards[0],guards[1]if exp else None));admit_ms=(time.perf_counter()-t)*1000;require(type(ls[1])is DormantFeature if exp==0 else ls[1].current(),'exact dormant vs active state')
        if exp==0:
            # Actual cold dormant capability cannot be serialized as active
            # or silently rebound to a different feature/scope/model.
            z=ls[1];dd=decode(z.descriptor,512*1024)
            for change in (dict(active=True),dict(feature=8 if z.feature!=8 else 17),dict(scope='foreign-asserted'),dict(mode='exact_consensus' if dd['mode']=='strict' else 'strict')):
                fake=replace(z,descriptor=encode({**dd,**change}));refuse(lambda:capture((ls[0],fake)))
            refuse(lambda:capture((ls[0],replace(z,retired=False))))
            require(not z.current(),'adversarial capture cannot activate retired view')
            print('adversarial dormant capture 5/5 refused',name,flush=True)

        parent=new;laws=list(ls);views=tuple(l.view for l in laws);g=p.body;src=g.owner;normal=Observer(g);require(not normal.status().law_ready,'ordinary global cell restriction still enforced after cold source restore');after=state(exp)
        for a,b in zip(before,after,strict=True):
            for u,v in zip(a,b,strict=True):require(u['result']==v['result']and u['factual']==v['factual']and u['blue']==v['blue']and u['yellow']==v['yellow'],'exact source/scoped hypothesis semantics after cold restart')
        rows.append(dict(phase=name,state=g._state(),scopeA_hypotheses=15,scopeA_observed=1,scopeB=exp,original_body_bytes=len(sole.raw),container_bytes=len(c.raw),increment_bytes=len(c.raw)-len(sole.raw),capture_ms=capture_ms,prepare_ms=prepare_ms,admit_ms=admit_ms,one_source_journal=True,ordinary_status=normal.status().status));Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,exp,rows[-1]['increment_bytes'],flush=True)
    restart('active_cold',16);s=sp[1][0][1];write(tuple(Revoke(_receipt(p))for p,r in src._active.values() if r.event==s.tag+'-event-2'and r.scope==scopes[1]));require(laws[1].retired,'actual local scoped source revoke');restart('retired_source_missing',0);refuse(lambda:admit_dormant(laws[1],guards[1]))
    write(op(s,1,'fit1',(2,),1));require(type(laws[1])is DormantFeature and not laws[1].current(),'actual source restored but access dormant');restart('retired_source_restored',0);refuse(lambda:admit_dormant(laws[1],guards[0]));laws[1]=admit_dormant(laws[1],guards[1]);state(16);restart('explicit_scope_requalified_cold',16)
    return dict(seed=seed,rep=rep,fit_each=160,cal_each=64,held_each=16,guard_each=24,rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287831,'flat'),(287833,'compact'))
    for seed,rep in pairs:
        x=run(seed,rep);Path('enrolled_checkpoint_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

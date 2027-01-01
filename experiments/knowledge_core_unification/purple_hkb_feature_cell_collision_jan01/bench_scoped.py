"""Actual identical categorical cells / different verified source scopes.
Global Tape cannot house the two histories. Scope-specific feature access
preserves each independent relation, rejects false scope attribution and
quarantines conflict only within the affected scope.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require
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

def run(seed,rep,incremental=False):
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
        guard=KnowledgeBody('scoped-guard-'+str(seed)+'-'+str(i),sorted({j for s in gs for j in s.ids}),SCHEMA,deep_limit=4096);install(guard,gs,i,'independent-guard'+str(i));go=make(guard,seed+i+1,'flat');guards.append(Guard.make(go,tuple(sorted(mid(s,i)for s in gs)),17));l,p=Law.train(views[i],17,guards[i],'rule',seed);laws.append(l);reports.append(p)
        tr=KnowledgeBody('scoped-held-'+str(seed)+'-'+str(i),sorted({j for s in hs for j in s.ids}),SCHEMA,deep_limit=4096);install(tr,hs,i,'independent-held-target'+str(i),(2,));ys=[]
        for s in hs:
            q=qualify(tr,mid(s,i));require(q is not None,'actual independent target receipt');ys.append(np.array(q.after[17][1]))
        truth.append(ys)
    require(sum(len(views[i].arrays(17)[0]['fit'][0])for i in(0,1))==320,'distinct actual same-cell scope rows both remain qualified');a=laws[0];ad=a.digest;astamp=a.stamp;rows=[];priorA=None;qs=tuple(tuple((req(s,i),17)for s in sp[i][3])for i in(0,1))
    def write(batch):
        nonlocal parent,views
        n=len(src._journal);change,state=normal.write(tuple(batch));require(len(src._journal)==n+len(batch),'one actual CAS');tr=g.transition;metrics={}
        if incremental:
            new,pm=feature_delta(parent,tr);nv,sm=update_scopes(views,new,tr);t=time.perf_counter();cold=View(g);coldv=tuple(ScopedAccess(cold,s)for s in scopes);cm=(time.perf_counter()-t)*1000;require(new.exact(cold)and all(same_scope(a,b)for a,b in zip(nv,coldv,strict=True)),'independent full actual source and per-scope reconstruction differs');metrics=dict(parent_update=pm,scope_update=sm,independent_cold_ms=cm,exact=True)
        else:new=View(g);nv=tuple(ScopedAccess(new,s)for s in scopes)
        z=[l.advance(nv[i],tr)for i,l in enumerate(laws)];require(len(src._journal)==n+len(batch),'scope view attempted another source operation');parent=new;views=nv;return dict(actual_mutations=len(batch),scope_updates=z,ordinary_status=state.status,ordinary_reason=state.reason,metrics=metrics)
    for i in(0,1):
        for j in range(0,len(sp[i][3]),8):write(tuple(z for s in sp[i][3][j:j+8]for z in op(s,i,'held-prefix'+str(i),(0,1))))
    write(op(probe,1,'held-conflict-probe',(0,1)));require(all(l.current()for l in laws),'actual independent held prefixes')
    # Deliberately caller supplies a B target with genuine A prefix. Exact
    # source scope match (not claimed metadata) must refuse.
    a0=qs[0][0][0];b0=qs[1][0][0];mixed=replace(b0,first=a0.first,second=a0.second)
    def step(name,nb,collision=None,mutation=None):
        nonlocal priorA
        rr=[json.loads(issue(views[i],laws[i],qs[i]))['results']for i in(0,1)];require(tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in rr)==(16,nb),'actual source-scope access counts')
        for i in(0,1):
            for z,y in zip(rr[i],truth[i],strict=True):
                if z['result']['status']=='hypothesis':require(np.max(np.abs(np.asarray(z['result']['weights'])-y))<1e-6,'actual per-scope held target field')
        require(laws[0]is a and a.current()and a.digest==ad and a.stamp==astamp,'unrelated actual A scope exact access');
        if priorA is None:priorA=rr[0]
        else:require(priorA==rr[0],'exact old A scope result/receipt/model')
        z=json.loads(issue(views[1],laws[1],((mixed,17),)))['results'][0];require(z['result']['status']!='hypothesis','caller asserted scope cannot override actual prefix proof')
        c=views[1].collision(17,fit[0].cell);require((c[0]if c else None)==collision,'actual only within-scope quarantine');p=json.loads(issue(views[1],laws[1],((req(probe,1),17),)))['results'][0]
        if c:require(p['result']['status']=='feature_cell_quarantined','actual same-scope conflicting cell refused')
        fact=json.loads(issue(views[1],laws[1],((req(sp[1][0][0],1),17),)))['results'][0];require(fact['result']['status']=='observed_fact','actual scoped fact not erased')
        rows.append(dict(phase=name,state=g._state(),scopeA=16,scopeB=nb,global_unique=parent.stamps[fi].count,global_collisions=len(parent.collisions[fi]),scope_unique=[v.stamps[fi].count for v in views],B_collision=collision,mixed_prefix_status=z['result']['status'],B_target_status=fact['result']['status'],probe_status=p['result']['status'],mutation=mutation));Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,nb,flush=True)
    step('same_categorical_cells_distinct_actual_scopes',16)
    s=sp[1][0][1];z=write(tuple(Revoke(_receipt(p))for p,r in src._active.values() if r.event==s.tag+'-event-2'and r.scope==scopes[1]));require(laws[1].retired,'actual local B source revoke');step('B_source_revoked',0,mutation=z)
    z=write(op(s,1,'fit1',(2,),1));require(laws[1].retired,'actual source restore no auto');step('B_source_restored_no_auto',0,mutation=z);laws[1]=laws[1].confirm(views[1],guards[1]);step('B_explicit_scope_requalification',16)
    z=write(op(extra,1,'B-conflict'));require(laws[1].retired and views[1].collision(17,fit[0].cell)[0]=='duplicate_conflict','same actual scope conflicting cell separately quarantined');step('B_same_scope_collision',0,'duplicate_conflict',z);laws[1],p=Law.train(views[1],17,guards[1],'rule',seed+1);step('B_refit_without_conflicting_cell',16,'duplicate_conflict',dict(report=p))
    z=write(tuple(Revoke(_receipt(p))for p,r in src._active.values() if r.event==extra.tag+'-event-2'and r.scope==scopes[1]));require(laws[1].retired,'no auto restoration');step('B_collision_removed',0,mutation=z);laws[1]=laws[1].confirm(views[1],guards[1]);step('B_final_explicit_requal',16)
    return dict(seed=seed,rep=rep,incremental=incremental,fit_each=160,cal_each=64,held_each=16,guard_each=24,model_bytes=sum(spec_bytes(l.spec)for l in laws),rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='delta'),)if len(sys.argv)>1 else ((287801,'flat',False),(287803,'compact',True))
    for seed,rep,incremental in pairs:
        x=run(seed,rep,incremental);Path('scoped_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

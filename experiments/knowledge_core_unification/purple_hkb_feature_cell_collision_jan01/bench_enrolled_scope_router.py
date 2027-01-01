"""Actual explicitly enrolled feature-scope router vs matched global access.
New genuine observation outside enrollment preserves the exact old access;
same selected source withdrawal retires only its own scope.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require,encode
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
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .scope_router import read as route_read,verify as route_verify,read_batch,verify_batch

def run(seed,rep,incremental=True):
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
    views=tuple(ScopedAccess(parent,s)for s in scopes);guards=[];truth=[];laws=[];global_laws=[];reports=[]
    for i,(f,c,gs,hs)in enumerate(sp):
        guard=KnowledgeBody('scoped-guard-'+str(seed)+'-'+str(i),sorted({j for s in gs for j in s.ids}),SCHEMA,deep_limit=4096);install(guard,gs,i,'independent-guard'+str(i));go=make(guard,seed+i+1,'flat');guards.append(Guard.make(go,tuple(sorted(mid(s,i)for s in gs)),17));l,p=Law.train(views[i],17,guards[i],'rule',seed);global_laws.append(l);laws.append(EnrolledLaw(views[i],17,mask_for(views[i],17),l.spec,guards[i]));reports.append(p)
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
        z=[l.advance(nv[i],tr)for i,l in enumerate(laws)];gz=[l.advance(nv[i],tr)for i,l in enumerate(global_laws)];require(len(src._journal)==n+len(batch),'scope view attempted another source operation');parent=new;views=nv;return dict(actual_mutations=len(batch),scope_updates=z,global_updates=gz,ordinary_status=state.status,ordinary_reason=state.reason,metrics=metrics)
    for i in(0,1):
        for j in range(0,len(sp[i][3]),8):write(tuple(z for s in sp[i][3][j:j+8]for z in op(s,i,'held-prefix'+str(i),(0,1))))
    write(op(probe,1,'held-conflict-probe',(0,1)));require(all(l.current()for l in laws),'actual independent held prefixes')
    pairs=[];original_A=laws[0];original_digest=original_A.digest;old_A_rows=None
    for sa,sb in zip(sp[0][3],sp[1][3],strict=True):
        require(sa.cell==sb.cell and sa.target_pred==sb.target_pred,'identical actual categorical coordinates across scopes')
        ea=tuple(_id(scopes[0],sa.tag+'-event-'+str(j))for j in(0,1));eb=tuple(_id(scopes[1],sb.tag+'-event-'+str(j))for j in(0,1));pairs.append((ea,eb,sa.target_pred))
    def inp(f,s,p,expected=None):return (tuple(sorted(f)),tuple(sorted(s)),p,expected)
    def step(name,Bcurrent,observed):
        nonlocal old_A_rows
        require(laws[0]is original_A and original_A.current()and original_A.digest==original_digest,'unrelated actual new target leaves exact enrollment/model')
        requests=[]
        for ea,eb,p in pairs:requests.extend((inp((ea[0],),(ea[1],),p),inp((eb[0],),(eb[1],),p),inp((ea[0],eb[0]),(ea[1],eb[1]),p,scopes[0]),inp((ea[0],),(eb[1],),p),inp((ea[0],),(ea[1],),p,scopes[1]),inp(('0'*64,),(ea[1],),p)))
        result={};batches=[];t=time.perf_counter()
        for i in range(0,len(requests),48):
            q=tuple(requests[i:i+48]);raw=read_batch(parent,tuple(laws),q);require(verify_batch(raw,parent,tuple(laws),q),'independent exact batched router receiver');v=json.loads(raw);result.update(zip(q,v['rows'],strict=True));batches.append(v['unique_scope_routes'])
        elapsed=(time.perf_counter()-t)*1000
        # Fair direct, same measured query subset locked before evaluation.
        sample=tuple(requests[:6]);t=time.perf_counter();br=json.loads(read_batch(parent,tuple(laws),sample));bt=(time.perf_counter()-t)*1000;t=time.perf_counter()
        for q,z in zip(sample,br['rows'],strict=True):
            a,b,p,e=q;ref=route_read(parent,tuple(laws),a,b,p,expected_scope=e);require(encode(z)==ref,'batched same-cut actual proof differs from strong direct query')
        dt=(time.perf_counter()-t)*1000
        def get(f,s,p,expected=None):return result[inp(f,s,p,expected)]
        Arows=[];counts=dict(unique_A=0,unique_B=0,ambiguous=0,wrong_scope=0,mixed=0,unknown=0,observed_A=0,ambiguous_one_unqualified=0,ambiguous_with_observed=0);sep=[]
        for k,(ea,eb,p)in enumerate(pairs):
            ra=get((ea[0],),(ea[1],),p);rb=get((eb[0],),(eb[1],),p);require(ra['route_status']==rb['route_status']=='unique_actual_source_route','actual exact receipt pair unique')
            x=ra['chosen']['evidence']['result'];require(np.max(np.abs(np.asarray(x['weights'])-truth[0][k]))<1e-6,'A actual independent held truth')
            if observed and k==0:require(x['status']=='observed_fact','actual observed A target read');counts['observed_A']+=1
            else:require(x['status']=='hypothesis','A independent qualified context law');counts['unique_A']+=1
            if k>0:Arows.append(ra['chosen']['evidence'])
            if Bcurrent:
                x=rb['chosen']['evidence']['result'];require(x['status']=='hypothesis'and np.max(np.abs(np.asarray(x['weights'])-truth[1][k]))<1e-6,'B actual independent held truth');counts['unique_B']+=1
            else:require(rb['chosen']is None and rb['candidates'][0]['status']=='stale_or_unqualified_feature_law','retired B actual route no access')
            z=get((ea[0],eb[0]),(ea[1],eb[1]),p,scopes[0]);require(z['route_status']=='ambiguous_actual_prefixes'and z['chosen']is None and len(z['candidates'])==2 and len(z['route_proof']['unqualified_pairs'])==2,'caller scope assertion cannot resolve two actual source prefix pairs');counts['ambiguous']+=1
            sts={c['status']for c in z['candidates']}
            if not Bcurrent:require('stale_or_unqualified_feature_law'in sts,'retired candidate not silently dropped');counts['ambiguous_one_unqualified']+=1
            if observed and k==0:require('observed_fact'in sts,'one actual observed target does not resolve ambiguous input occurrence');counts['ambiguous_with_observed']+=1
            if Bcurrent and not(observed and k==0):
                x,y=[np.asarray(c['evidence']['result']['weights'])for c in z['candidates']];sep.append(float(np.max(np.abs(x-y))))
            z=get((ea[0],),(eb[1],),p);require(z['route_status']=='no_qualified_route' and z['chosen']is None,'mixed actual scope refusal');counts['mixed']+=1
            z=get((ea[0],),(ea[1],),p,scopes[1]);require(z['route_status']=='asserted_scope_mismatch'and z['chosen']is None,'wrong asserted scope refused');counts['wrong_scope']+=1
            z=get(('0'*64,),(ea[1],),p);require(z['route_status']=='no_qualified_route'and z['chosen']is None,'unregistered actual event ID refuses');counts['unknown']+=1
        require(not sep or min(sep)>1e-3,'incompatible actual scoped fields stay separate')
        if old_A_rows is None:old_A_rows=Arows
        else:require(old_A_rows==Arows,'all 15 other A hypotheses exact rows and original proof')
        globalA=json.loads(issue(views[0],global_laws[0],tuple(qs[0])))['results'];gcount=sum(z['result']['status']=='hypothesis'for z in globalA);gstatuses={}
        for z in globalA:gstatuses[z['result']['status']]=gstatuses.get(z['result']['status'],0)+1
        rows.append(dict(phase=name,state=g._state(),counts=counts,min_candidate_separation=min(sep)if sep else None,batch_verify_elapsed_ms=elapsed,batch_unique_routes=batches,matched_sample_batch_ms=bt,matched_sample_direct_ms=dt,matched_exact_proofs=len(sample),global_A_hypotheses=gcount,global_A_statuses=gstatuses,global_A_current=global_laws[0].current(),enrolled_A_digest=original_digest,metadata_heap=heap(laws[0].selection)));Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,counts,flush=True)
    step('actual_source_receipt_scope_router',True,False)
    sa=sp[0][3][0];write(op(sa,0,'actual-held-observation',(2,)));require(laws[0].current()and laws[1].current()and global_laws[0].retired and global_laws[1].current(),'explicit A membership preserves old access; matched global A retires on actual unrelated new target')
    ea,eb,p=pairs[0];z=json.loads(route_read(parent,tuple(laws),tuple(sorted((ea[0],eb[0]))),tuple(sorted((ea[1],eb[1]))),p));require(z['route_status']=='ambiguous_actual_prefixes'and z['chosen']is None and {x['status']for x in z['candidates']}=={'observed_fact','hypothesis'},'actual measured target does not resolve ambiguous source occurrence')
    step('actual_A_new_target_old_enrollment_retained_input_still_ambiguous',True,True)
    # Stronger matched conventional full-scope requalification: actual new
    # target is now source experience, independent guard remains fixed; all
    # other held source labels are never supplied. Report refusal/overlap.
    try:global_laws[0]=global_laws[0].confirm(views[0],guards[0]);mstat='global_requalified'
    except ValueError:mstat='global_guard_refused'
    step('stronger_global_control_'+mstat,True,True)
    s=sp[1][0][1];write(tuple(Revoke(_receipt(p))for p,r in src._active.values() if r.event==s.tag+'-event-2'and r.scope==scopes[1]));require(laws[1].retired,'actual selected B source revoke');step('B_retired_but_actual_input_occurrence_remains',False,True)
    write(op(s,1,'fit1',(2,),1));require(laws[1].retired,'actual source restore no automatic access');step('B_actual_source_restored_no_auto',False,True);laws[1]=laws[1].confirm(views[1],guards[1]);
    try:global_laws[1]=global_laws[1].confirm(views[1],guards[1])
    except ValueError:pass
    step('B_explicit_scope_requalification',True,True)
    return dict(seed=seed,rep=rep,fit_each=160,cal_each=64,held_each=16,guard_each=24,model_bytes=sum(spec_bytes(l.spec)for l in laws),rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287825,'compact'),(287827,'flat'))
    for seed,rep in pairs:
        x=run(seed,rep,True);Path('enrolled_scope_router_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

"""One actual source with deliberate identical categorical cells across
feature8 and two differently scoped feature17 histories; role/factor and
explicit source receipt router share sole M despite ordinary Tape refusal.
"""
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt,_id
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,Request,addr,qualify,alpha_of
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import spec_bytes
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from experiments.knowledge_core_unification.purple_hkb_same_owner_tape_jan01.observer import Observer
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw,mask_for,selected
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import select
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make
from source34 import build,panel,bridge_write,scope_key,RBRIDGE,SCOPE_IN
from bench29 import reachable_numeric,theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from sole_deep import SoleSurface
from feature_context_coordinator import Coordinator,issue,receive

def run(seed,rep,*,fault_probe=False):
    start=time.perf_counter();w=World(seed);scopes=('laboratory-local8','laboratory-A','laboratory-B');fw=build(80601);fo=fw['body'].owner
    def authored(s,i):
        tag=('L','A','B')[i];f=8 if i==0 else 17;st=tuple({f:x[f]}for x in s.states)
        if i:
            x=np.asarray(st[2][f]);a=alpha_of(x,st[3][f]);z=a+(.06 if i==1 else-.06);require(a is not None and 0<z<1,'authored bounded field');st=(*st[:3],{17:tuple(map(float,(1-z)*x+z*np.roll(x,1)))})
        return replace(s,tag=tag+'-'+s.tag,ids=tuple(tag+'-'+q for q in s.ids),states=st)
    sp=tuple(([authored(s,i)for s in w.fit[:256 if i==0 else 136]],[authored(s,i)for s in w.cal[:64 if i==0 else 24]],[authored(s,i)for s in w.held[:24]],[authored(s,i)for s in w.held[24:32]])for i in(0,1,2))
    def op(s,i,group,which=(0,1,2),revision=0):return tuple(Write(paired(s.tag+'-event-'+str(j),group+'-'+x,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=(scopes[i],s.context,s.time-2+j),revision=revision),None if revision==0 else revision-1)for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred))if j in which for x in ('red','blue'))
    def install(owner,ss,i,group,which=(0,1,2)):
        for s in ss:
            for z in op(s,i,group,which):owner.write(z.packet,expected_prior=z.expected_prior)
    def req(s,i):
        a=lambda j,p,l:addr((scopes[i],s.context,s.time-2+j),p,l)
        return Request(a(0,s.before_pred,s.ids[0]),a(1,s.middle_pred,s.ids[1]),a(2,s.target_pred,s.ids[2]),s.cell,s.tag)
    def mid(s,i):return _id(scopes[i],s.tag+'-event-2')
    all_s=[s for f,c,gs,hs in sp for s in f+c+hs];anchors=set(fo._anchors)|{j for s in all_s for j in s.ids};schema=dict(SCHEMA)|dict(fo.roles);init_sources=6*sum(len(f)+len(c)for f,c,gs,hs in sp)+len(fo._journal);future_upper=4*24+32;require(len(anchors)<=4096 and init_sources+future_upper<=4096,'locked actual identity/source cap')
    src=KnowledgeBody('feature-context-'+str(seed),sorted(anchors),schema,deep_limit=4096)
    for i,(f,c,gs,hs)in enumerate(sp):install(src,f,i,'fit'+str(i));install(src,c,i,'cal'+str(i))
    for o,raw in fo._journal:require(o=='write','actual initial factor observations');src.write(raw)
    PersistentAtlas.attach(src);policy=CodecPolicy(tuple(sorted(schema)),fw['seed'],representation=rep,locality='direct'if rep=='flat'else'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19);body=PersistentCompactGate(src,policy,100000000);ordinary=Observer(body);require(not ordinary.status().law_ready,'ordinary globally duplicate cells refuse optional tape, no bypass')
    parent=View(body);views=(parent,ScopedAccess(parent,scopes[1]),ScopedAccess(parent,scopes[2]));guards=[];truth=[];laws=[]
    for i,(f,c,gs,hs)in enumerate(sp):
        feature=8 if i==0 else 17;guard=KnowledgeBody('feature-context-guard-'+str(seed)+'-'+str(i),sorted({j for s in gs for j in s.ids}),SCHEMA,deep_limit=4096);install(guard,gs,i,'independent-guard'+str(i));go=make(guard,seed+i+1,'flat');guards.append(Guard.make(go,tuple(sorted(mid(s,i)for s in gs)),feature));mask=mask_for(views[i],feature);_,data=selected(views[i],feature,mask);xx,yy=data['fit'];cx,cy=data['validate'];spec,report=select('tt'if i==0 else'rule',xx,yy,cx,cy,seed);print('actual-fit-cal-preflight',i,len(xx),len(cx),report['admitted'],flush=True);require(spec is not None and report['admitted'],'actual selected feature law fit/cal refused');l=EnrolledLaw(views[i],feature,mask,spec,guards[i]);laws.append(l)
        tr=KnowledgeBody('feature-context-held-'+str(seed)+'-'+str(i),sorted({j for s in hs for j in s.ids}),SCHEMA,deep_limit=4096);install(tr,hs,i,'independent-held-target'+str(i),(2,));ys=[]
        for s in hs:
            z=qualify(tr,mid(s,i));require(z is not None,'actual independent target receipt');ys.append(np.array(z.after[feature][1]))
        truth.append(ys)
    surface=SoleSurface(body);fw['body']=surface;factor=FactorPublic(CarrierAdapter(dict(body=surface,tag=fw['tag'],width=fw['width']),theta()));m=Coordinator.over(body,parent,laws[0],tuple(laws[1:]),factor);initial0=laws[0];initialA=laws[1];old0=initial0.digest;oldA=initialA.digest
    def write(batch):
        n=len(src._journal);z=m.write(tuple(batch));require(z['actual_receipt_mutations']==len(batch)and len(src._journal)==n+len(batch)and z['source_replayed']is False,'one actual source CAS');require(m.local is initial0 and m.local.current()and m.local.digest==old0 and m.scopes[0]is initialA and m.scopes[0].current()and m.scopes[0].digest==oldA,'unrelated actual local8 and scope A exact access');return z
    write(bridge_write(fw,RBRIDGE[1],'actual-bridge-B'))
    for i in(0,1,2):write(tuple(z for s in sp[i][3]for z in op(s,i,'held-prefix'+str(i),(0,1))))
    p=panel(fw);paths=(p['A'],p['B'],p['ambiguous_roles']);f=(paths[0].cues[0],);reads=(_probe(scope_key(fw['tag'],RBRIDGE[0],SCOPE_IN)).wire(),);local=tuple((req(s,0),8)for s in sp[0][3]);inputs=[]
    for a,b in zip(sp[1][3],sp[2][3],strict=True):
        require(a.cell==b.cell and a.target_pred==b.target_pred,'matching categorical coordinate');ea=tuple(_id(scopes[1],a.tag+'-event-'+str(j))for j in(0,1));eb=tuple(_id(scopes[2],b.tag+'-event-'+str(j))for j in(0,1));p=a.target_pred
        inputs.extend((((ea[0],),(ea[1],),p,None),((eb[0],),(eb[1],),p,None),(tuple(sorted((ea[0],eb[0]))),tuple(sorted((ea[1],eb[1]))),p,scopes[1]),((ea[0],),(eb[1],),p,None)))
    inputs=tuple(inputs);rows=[];prior=None;oldL=None;oldArows=None
    def step(name,B,observed):
        nonlocal prior,oldL,oldArows
        t=time.perf_counter();raw=issue(m,reads,f,local,paths,inputs);ms=(time.perf_counter()-t)*1000;require(receive(raw,m,reads,f,local,paths,inputs)['status']=='verified_separate_evidence_only','actual complete cross-colour proof');v=json.loads(raw)['body'];l=v['feature_local']['results'];q=v['scope_router']['rows'];require([z['result']['status']for z in v['role_path_resonances']]==['candidate_only','candidate_only','ambiguous_paths'],'actual role proof unchanged')
        require(all(z['result']['status']=='hypothesis' and np.max(np.abs(np.asarray(z['result']['weights'])-y))<1e-6 for z,y in zip(l,truth[0],strict=True)),'independent actual local8 field')
        if oldL is None:oldL=l
        else:require(oldL==l,'actual untouched feature8 exact rows')
        arows=[]
        for k in range(8):
            a,b,c,d=q[4*k:4*k+4];x=a['chosen']['evidence']['result'];require(np.max(np.abs(np.asarray(x['weights'])-truth[1][k]))<1e-6,'A actual independent held truth')
            require(x['status']==('observed_fact'if observed and k==0 else'hypothesis'),'typed actual A result')
            if k>0:arows.append(a['chosen']['evidence'])
            if B:require(b['chosen'] is not None and np.max(np.abs(np.asarray(b['chosen']['evidence']['result']['weights'])-truth[2][k]))<1e-6,'B actual independent truth')
            else:require(b['chosen']is None and b['candidates'][0]['status']=='stale_or_unqualified_feature_law','retired B access')
            require(c['route_status']=='ambiguous_actual_prefixes'and c['chosen']is None and len(c['candidates'])==2 and d['route_status']=='no_qualified_route' and d['chosen']is None,'actual ambiguous/mixed prefix refusal')
        if oldArows is None:oldArows=arows
        else:require(oldArows==arows,'exact original explicit A enrollment rows')
        require(reachable_numeric(m)==dict(raw=0,compact=1),'no duplicate numerical M')
        fake=json.loads(raw);fake['body']['scope_router']['rows'][2]['chosen']=fake['body']['scope_router']['rows'][2]['candidates'][0];fake['evidence_sha256']=sha256(encode(fake['body'])).hexdigest();require(receive(encode(fake),m,reads,f,local,paths,inputs)['status']!='verified_separate_evidence_only','forged ambiguity resolution refused')
        rows.append(dict(phase=name,state=m.current_source(),local8=8,scopeA=7 if observed else 8,observed_A=1 if observed else 0,scopeB=8 if B else 0,ambiguous=8,mixed_refusal=8,role=['candidate_only','candidate_only','ambiguous_paths'],wire_bytes=len(raw),issue_ms=ms));prior=raw;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,B,observed,flush=True)
    def mutate(batch):
        v=write(batch);require(receive(prior,m,reads,f,local,paths,inputs)['status']=='stale_or_wrong_cut','old source frame must refuse');new=View(body);require(m.view.exact(new)and all(v.parent is m.view for v in m._scope_views),'actual independent complete current cell proof')
    step('initial_distinct_actual_scopes_same_cells',True,False);s=sp[1][3][0];mutate(op(s,1,'actual-observed-target',(2,)));step('A_observed_actual_target_no_enrollment_overwrite',True,True)
    s=sp[2][0][0];mutate(tuple(Revoke(_receipt(p0))for p0,z in src._active.values() if z.event==s.tag+'-event-2'and z.scope==scopes[2]));require(m.scopes[1].retired,'actual local selected B source revoke');step('B_retired_no_false_resolution',False,True)
    mutate(op(s,2,'fit2',(2,),1));require(m.scopes[1].retired,'actual source restore no automatic admission');step('B_source_restored_no_auto',False,True);m.confirm_scope(1,guards[2]);step('B_explicit_scope_requalification',True,True)
    failures=[]
    if fault_probe:
        # Inject failure ONLY in optional derived proof construction after a
        # real source mutation; source receipts and ordinary M are untouched.
        # This is an exposed crash-path regression, not another held cohort.
        import feature_context_coordinator as fc
        delta0,view0=fc.feature_delta,fc.View
        def fail(*a,**k):raise ValueError('injected optional derivation failure')
        def check(name,batch,expected,fail_cold):
            n=len(src._journal);cut=m.current_source()
            try:
                fc.feature_delta=fail
                if fail_cold:fc.View=fail
                z=m.write(tuple(batch))
            finally:fc.feature_delta,fc.View=delta0,view0
            require(z['derived_status']==expected and z['source_replayed']is False and z['actual_receipt_mutations']==len(batch) and len(src._journal)==n+len(batch) and m.current_source()[0]==cut[0]+len(batch),'committed source never replayed after optional failure')
            require(m.local.retired and all(l.retired for l in m.scopes),'missed optional transition never silently retains authority')
            raw=issue(m,reads,f,local,paths,inputs);require(receive(raw,m,reads,f,local,paths,inputs)['status']=='verified_separate_evidence_only','current factual/role envelope survives optional failure');v=json.loads(raw)['body'];require([x['result']['status']for x in v['role_path_resonances']]==['candidate_only','candidate_only','ambiguous_paths'],'independent role evidence survives')
            if expected=='derived_unavailable':require(v['feature_local']is None and v['scope_router']['rows']==[] and v['scope_router']['status']=='derived_unavailable','unavailable optional view cannot emit hypothesis')
            else:
                require(v['scope_router']['rows'][0]['chosen']['status']=='observed_fact'and all(x['result']['status']!='hypothesis'for x in v['feature_local']['results']),'actual observed source preserved; no stale optional hypotheses')
                require(all(c['status']!='hypothesis' for r in v['scope_router']['rows'] for c in r['candidates']),'no stale scoped hypothesis')
            require(reachable_numeric(m)==dict(raw=0,compact=1),'no duplicate numerical M after failure')
            failures.append(dict(phase=name,source_epoch=m.current_source()[0],status=expected,source_mutations=len(batch),no_source_replay=True,role_current=True,optional_laws_retired=True));print(seed,rep,name,expected,flush=True)
        revoke=lambda:tuple(Revoke(_receipt(p0))for p0,z in src._active.values() if z.event==s.tag+'-event-2'and z.scope==scopes[2])
        check('committed_delta_failure',revoke(),'cold_rebuilt_retired',False)
        check('committed_cold_derived_failure',op(s,2,'fit2',(2,),2),'derived_unavailable',True)
        check('next_actual_cas_recovers_cold_no_authority',revoke(),'cold_rebuilt_retired',False)
        require(receive(issue(m,reads,(),(),(),()),m,reads,(),(),(),())['status']=='verified_separate_evidence_only','standalone factual reads allow no scope requests')
    return dict(failure_regression=failures,seed=seed,rep=rep,fit8=256,cal8=64,fit_scope_each=136,cal_scope_each=24,actual_initial_sources=init_sources,future_source_upper=future_upper,scope_model_bytes=sum(spec_bytes(x.spec)for x in m.scopes),local_model_bytes=spec_bytes(m.local.spec),ordinary_initial=ordinary.status().status,rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287841,'flat'),(287843,'compact'))
    for seed,rep in pairs:
        x=run(seed,rep,fault_probe='--fault' in sys.argv);Path('feature_context_'+str(seed)+('_fault' if '--fault' in sys.argv else '')+'.json').write_text(json.dumps(x,indent=2)+'\n')

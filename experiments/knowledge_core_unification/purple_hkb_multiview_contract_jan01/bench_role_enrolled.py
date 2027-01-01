"""One real source + M + Tape + explicit semantic role-pair paths.
Actual scope/source acquisition independent from packed enrollment and local8.
"""
from pathlib import Path
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import target_ops
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import initial_roster
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import PackedLaw
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from source34 import build,panel,bridge_write,revoke,scope_key,live,RBRIDGE,SCOPE_IN
from fixture27 import packet,EMPTY
from fixture import combined
from role_coordinator import RolePathCoordinator
from bench29 import reachable_numeric
from enrolled import Enrolled
from envelope import issue,receive

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    (w,fw,core,l),boot=timed(lambda:combined(seed,rep=rep,factor_world=build(80601)))
    obs=core.domains.actual;_,_,chosen,_,_=train(obs.tape,seed,features=(17,));g=chosen.get(17);require(g is not None,'actual source feature17')
    law,law_ms=timed(lambda:PackedLaw.from_global(obs,g,initial_roster(obs,17)));m=Enrolled(RolePathCoordinator(core),law)
    act=core.domains.active();require(len(act)>=2,'independent qualified local domains');ss=[next(s for s in w.held if slot(s.cell)==i)for i in act]
    qs=tuple((request(s),8)for s in ss);other=tuple((request(s),f)for s in ss for f in (17,27,35));p=panel(fw);ps=(p['A'],p['B'],p['ambiguous_roles']);f=(ps[0].cues[0],)
    read=(_probe(scope_key(fw['tag'],RBRIDGE[0],SCOPE_IN)).wire(),);rows=[];prior=None;n=len(ss)
    def step(name,a,b,path_stat,change=None,partial=None):
        nonlocal prior
        raw,t=timed(lambda:issue(m,read,f,qs,ps,other));x=json.loads(raw);v,vt=timed(lambda:receive(raw,m,read,f,qs,ps,other));require(v['status']=='verified_separate_evidence_only','exact role-pair typed envelope')
        if prior is not None:require(prior!=raw,'actual change no proof mutation')
        prior=raw;ls=x['body']['domain_hypotheses']['results'];ys=x['body']['optional_law_hypotheses']['results'];rs=x['body']['role_path_resonances'];st=[r.get('result',r)['status']for r in rs]
        require(sum(z['status']=='hypothesis'for z in ls)==a and sum(z['result']['feature']==17 and z['result']['status']=='hypothesis'for z in ys)==b and st==path_stat,'typed source roles and independent law counts')
        if partial is not None:require(ls[0]['status']==partial[0]and ys[0]['result']['status']==partial[1],'partial actual target barrier')
        for s,z in zip(ss,ls,strict=True):
            if z['status']=='hypothesis':require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][8])))<1e-6,'held independent local law8 numerical field')
        for s,z in zip(ss,ys[::3],strict=True):
            if z['result']['status']=='hypothesis':require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))<1e-6,'held independent enrolled law17 numerical field')
        require(all(z['result']['status']!='hypothesis'for z in ys if z['result']['feature']in(27,35)),'different feature borrowed law')
        require(all(u['chart_time_is_occurrence_order']is False and u['context_scope']=='object_direction_incoming_outgoing_semantic_pair'for u in x['lanes']['uncertainty'][-3:])and 'path_resonances'not in x['body'],'no generic path cast')
        require(reachable_numeric(m)==dict(raw=0,compact=1),'no duplicate source M')
        rows.append(dict(phase=name,state=m.current_source(),law8=a,law17=b,role_path=st,path_counts=[r.get('result',{}).get('count')for r in rs],direct_scope_status=x['body']['source_reads'][0]['body']['factual']['status'],enrolled_digest=m.law.digest,source_current=m.law.source_current(),issue_ms=t,verify_ms=vt,heap=heap(m),change=change))
        print(seed,rep,name,a,b,st,flush=True);Path('partial_'+rep+'.json').write_text(json.dumps(rows,indent=2)+'\n')
    step('initial',0,0,['candidate_only','unresolved_refusal','unresolved_refusal'])
    old=m.law;z=m.write(prefix_ops(ss,'held-prefix')+bridge_write(fw,RBRIDGE[1],'actual-bridge-B'))
    step('acquire_prefix_and_independent_B',n,n,['candidate_only','candidate_only','ambiguous_paths'],z)
    s=ss[0];z=m.write(tuple(target_ops(s,states={17:s.states[3][17]})));require(old is m.law and m.law.current()and not g.current(),'unrelated actual target enrollment boundary')
    step('partial_target',n-1,n-1,['candidate_only','candidate_only','ambiguous_paths'],z,partial=('revoked_disputed_or_unknown_exception','observed_fact'))
    z=m.write(tuple(Revoke(_receipt(pin))for pin,r in core.body.owner._active.values() if r.event==s.tag+'-event-2'))
    step('partial_revoke',n-1,n-1,['candidate_only','candidate_only','ambiguous_paths'],z,partial=('revoked_disputed_or_unknown_exception','revoked_disputed_or_unknown_exception'))
    z=m.write(revoke(fw,'actual-bridge-A'));step('revoke_A_retains_B',n-1,n-1,['unresolved_refusal','candidate_only','unresolved_refusal'],z)
    z=m.write(bridge_write(fw,RBRIDGE[0],'restored-bridge-A'));step('restore_A',n-1,n-1,['candidate_only','candidate_only','ambiguous_paths'],z)
    event='scope-'+RBRIDGE[0]+'-'+SCOPE_IN;pin,row=live(fw,event)[0];z=m.write((Revoke(_receipt(pin)),))
    step('weak_A_semantic_scope',n-1,n-1,['unresolved_refusal','candidate_only','unresolved_refusal'],z)
    tag=fw['tag'];r0=fw['axes'][1][0];z=m.write((Write(packet(event,tag+'-new-scope-witness',RBRIDGE[0],SCOPE_IN,r0,EMPTY,fw['fields'][RBRIDGE[0],SCOPE_IN],(tag,'role-bridge-registry',0)),None),))
    step('restore_A_semantic_scope',n-1,n-1,['candidate_only','candidate_only','ambiguous_paths'],z)
    require(m.law is old and old.current(),'unrelated explicit enrolled source capability retained')
    return dict(seed=seed,rep=rep,fit=l.fit_count,cal=l.cal_count,held=n,boot_ms=boot,enrollment_ms=law_ms,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((287301,'flat'),(287303,'compact')):
        r=run(seed,rep);out.append(r);Path('role_enrolled_results.json').write_text(json.dumps(out,indent=2)+'\n')

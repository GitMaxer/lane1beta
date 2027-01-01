"""One real source + M + Tape + path bridge + local8 + explicit enrolled17.
Actual independent source acquisition/revocation and geometry pending.
"""
from pathlib import Path
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import target_ops
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import Law,initial_roster
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import PackedLaw
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from source31 import build,panel,writes,revoke,bridge_key,BRIDGE
from deep30strict import PathCue
from fixture import combined
from path_coordinator import PathCoordinator
from bench29 import reachable_numeric
from enrolled import Enrolled
from envelope import issue,receive

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    (w,fw,core,l),boot=timed(lambda:combined(seed,rep=rep,factor_world=build(80301,'raw')))
    obs=core.domains.actual;_,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'actual source feature17 independently qualified')
    law,law_ms=timed(lambda:PackedLaw.from_global(obs,global_law,initial_roster(obs,17)));m=Enrolled(PathCoordinator(core),law)
    act=core.domains.active();require(len(act)>=2,'at least two actual qualified local8 domains');ss=[next(s for s in w.held if slot(s.cell)==i)for i in act]
    qs=tuple((request(s),8)for s in ss);other=tuple((request(s),f)for s in ss for f in (17,27,35));cues={k:PathCue(v)for k,v in panel(fw).items()}
    ps=(cues['switch01'],cues['alias_wrong_object']);f=(ps[0].cues[0],)
    read=(_probe(bridge_key(fw['tag'],fw['xs'][fw['s1']],BRIDGE[0],fw['axes'][0][0])).wire(),)
    c0,c1,_=fw['axes'][0];rows=[];prior=None
    def step(name,a,b,pstat,change=None,partial=None):
        nonlocal prior
        raw,t=timed(lambda:issue(m,read,f,qs,ps,other));x=json.loads(raw);v,vt=timed(lambda:receive(raw,m,read,f,qs,ps,other));require(v['status']=='verified_separate_evidence_only','current cross-colour exact receipt')
        if prior is not None:require(prior!=raw,'actual change no envelope change')
        prior=raw;ls=x['body']['domain_hypotheses']['results'];ys=x['body']['optional_law_hypotheses']['results'];pss=[r.get('result',r)['status']for r in x['body']['path_resonances']]
        require(sum(z['status']=='hypothesis'for z in ls)==a and sum(z['result']['feature']==17 and z['result']['status']=='hypothesis'for z in ys)==b and pss==pstat,'separate actual local/enrolled/path expected results')
        if partial is not None:require(ls[0]['status']==partial[0] and ys[0]['result']['status']==partial[1],'partial actual field barrier')
        for s,z in zip(ss,ys[::3],strict=True):
            if z['result']['status']=='hypothesis':require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))<1e-6,'held independent enrolled law field')
        require(all(z['result']['status']!='hypothesis'for z in ys if z['result']['feature']in(27,35)),'different feature law borrowed')
        require(all(v['probability'] is None for v in x['lanes']['uncertainty'])and reachable_numeric(m)==dict(raw=0,compact=1),'no duplicate or hallucinated confidence')
        rows.append(dict(phase=name,state=m.current_source(),law8=[z['status']for z in ls],optional=[(z['result']['feature'],z['result']['status'])for z in ys],path=pss,law_digest=m.law.digest,source_current=m.law.source_current(),global_control_current=global_law.current(),issue_ms=t,verify_ms=vt,wire_bytes=len(raw),heap=heap(m),change=change))
        print(seed,rep,name,a,b,pss,flush=True)
        Path('partial_'+rep+'.json').write_text(json.dumps(rows,indent=2)+'\n')
        return x
    n=len(ss);step('initial',0,0,['candidate_only','unresolved_refusal'])
    z=m.write(prefix_ops(ss,'held-prefix')+writes(fw,'alias',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']))
    step('shared_prefix_and_alias_bridge',n,n,['candidate_only']*2,z)
    old=m.law;s=ss[0];z=m.write(tuple(target_ops(s,states={17:s.states[3][17]})))
    require(old is m.law and m.law.current()and not global_law.current(),'explicit selected source law survives unrelated actual validate target')
    step('partial_target',n-1,n-1,['candidate_only']*2,z,partial=('revoked_disputed_or_unknown_exception','observed_fact'))
    z=m.write(tuple(Revoke(_receipt(p))for p,r in core.body.owner._active.values() if r.event==s.tag+'-event-2'))
    require(m.law is old and m.law.current(),'unrelated target revoke keeps selected identity')
    step('partial_target_revoked',n-1,n-1,['candidate_only']*2,z,partial=('revoked_disputed_or_unknown_exception','revoked_disputed_or_unknown_exception'))
    z=m.write(revoke(fw,'alias'));step('alias_bridge_revoked',n-1,n-1,['candidate_only','unresolved_refusal'],z)
    i=act[0];s0=next(s for s in w.fit if slot(s.cell)==i);z=m.write(tuple(revision(s0,1,0,.2,restore=True)))
    require(old.retired and not m.law.current(),'selected actual source revision retires enrolled capability')
    step('selected_source_stale',n-1,0,['candidate_only','unresolved_refusal'],z)
    core.domains.confirm();m.confirm_law();require(m.law.current()and old.retired,'fresh current explicit source qualification')
    step('selected_explicit_requalify',n-1,n-1,['candidate_only','unresolved_refusal'])
    core.body.combined_budget=core.body.allocation()['combined'];z=m.write(writes(fw,'alias-reacquired',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']))
    require(z['source_change']=='source_committed_memory_pending'and m.law.source_current()and not m.law.current(),'actual geometry pending enrolled source authority stays separate')
    step('pending',0,0,['pending_memory']*2,z);z=m.resume(budget=100000000);step('resume',n-1,n-1,['candidate_only']*2,z)
    return dict(seed=seed,rep=rep,fit=l.fit_count,cal=l.cal_count,held=n,boot_ms=boot,enrollment_ms=law_ms,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((286901,'flat'),(286903,'compact')):
        r=run(seed,rep);out.append(r);Path('enrolled_results.json').write_text(json.dumps(out,indent=2)+'\n')

"""Actual integrated one-source local8 + explicit old/new feature17 bank +
role-pair path, matched new-only receipt withdrawal. No copy of M.
"""
from pathlib import Path
from dataclasses import replace
import time,json,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request,SCHEMA
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import select,spec_bytes
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import selected,PACK_BUILD_WORKSPACE
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import PackedLaw
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.branch_bank import BranchManager
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import ops,member,make
from source34 import build,panel,bridge_write,scope_key,RBRIDGE,SCOPE_IN
from fixture import combined
from role_coordinator import RolePathCoordinator
from bench29 import reachable_numeric
from branched import Branched
from envelope import issue,receive

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    (w,fw,core,l),boot=timed(lambda:combined(seed,rep=rep,factor_world=build(80601)))
    role=RolePathCoordinator(core);obs=core.domains.actual;act=core.domains.active()
    oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64];good=[s for s in w.fit if s.cell[0]==3][:39];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3];go,gn=older[:24],newer[:16]
    h0=[s for s in older[24:]if slot(s.cell)in act][:16];h1=[s for s in newer[16:]if slot(s.cell)in act][:16];extras=[s for s in newer[16:]if s not in h1]
    require(tuple(map(len,(oldfit,oldcal,good,newcal,go,gn,h0,h1)))==(160,64,39,24,24,16,16,16)and extras,'predeclared metadata qualified support; no outcome screen')
    e=replace(extras[0],partition='fit',states=tuple({17:x[17]}for x in extras[0].states))
    ss=h0+h1;local=tuple((request(s),8)for s in ss);optional=tuple((request(s),17)for s in ss);p=panel(fw);paths=(p['A'],p['B'],p['ambiguous_roles']);f=(paths[0].cues[0],)
    read=(_probe(scope_key(fw['tag'],RBRIDGE[0],SCOPE_IN)).wire(),)
    h=core.domains.state.handles
    # Actual source includes all already observed fit/cal histories; new
    # optional target chain deliberately measured feature17 only.
    z=role.write(tuple(ops(e,'new-only17'))+bridge_write(fw,RBRIDGE[1],'actual-bridge-B'));require(z['domain']['invalidated_domains']==()and core.domains.state.handles==h,'optional17 actual source independent of local8')
    for i in range(0,len(ss),8):role.write(prefix_ops(ss[i:i+8],'held-prefix'))
    require(core.domains.state.handles==h,'actual independent prefix acquisition not a local8 train write')
    members=tuple(sorted(map(member,oldfit+oldcal)));q,data=selected(obs,17,members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);fx,fy=data['fit'];cx,cy=data['validate'];spec,report=select('rule',fx,fy,cx,cy,seed)
    require(spec is not None and report['admitted'],'actual prior source subset rule qualified')
    old=PackedLaw._build(obs,17,members,spec);require(3 not in old.selection.support[0],'new typed context outside old enrolled support')
    goobj=KnowledgeBody('integrated-branch-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096)
    w.install(goobj,go,(0,1,2),'guard-old');w.install(goobj,gn,(0,1,2),'guard-new');gobs=make(goobj,seed+1,'flat')
    og=Guard.make(gobs,tuple(sorted(map(member,go))),17);ng=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    bm=BranchManager(old);candidate=bm.propose(tuple(sorted(old.members+tuple(map(member,good+newcal+[e])))),og,ng,seed+1,fit_budget=40,cal_budget=24);require(candidate.admissible,'actual protected new source law')
    bank,metrics=bm.commit_branch(candidate,axis=0,categories=(3,));m=Branched(role,bank);rows=[];prior=None;old_rows=None
    def step(name,a,b,change=None,exact_old=False):
        nonlocal prior,old_rows
        raw,t=timed(lambda:issue(m,read,f,local,paths,optional));x=json.loads(raw);v,vt=timed(lambda:receive(raw,m,read,f,local,paths,optional));require(v['status']=='verified_separate_evidence_only','actual complete distinct cross-colour proof')
        if prior is not None:require(prior!=raw,'actual change no proof mutation')
        prior=raw;ls=x['body']['domain_hypotheses']['results'];rs=x['body']['optional_law_hypotheses']['results'];ps=x['body']['role_path_resonances']
        require(all(y['status']=='hypothesis'for y in ls)and sum(z['result']['status']=='hypothesis'for z in rs[:16])==a and sum(z['result']['status']=='hypothesis'for z in rs[16:])==b,'independent typed old/new/local8 counts')
        require([z['result']['status']for z in ps]==['candidate_only','candidate_only','ambiguous_paths'],'unrelated actual role path proof')
        require(all(z['selected_context']=='old'for z in rs[:16])and all(z['selected_context']=='new'for z in rs[16:]),'actual independent context routing')
        for s,z in zip(ss,ls,strict=True):require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][8])))<1e-6,'held independent local8')
        for s,z in zip(ss,rs,strict=True):
            if z['result']['status']=='hypothesis':require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))<1e-6,'held independent branch17')
        if old_rows is None:old_rows=rs[:16]
        elif exact_old:require(rs[:16]==old_rows,'exact old trained capability rows retained')
        require(core.domains.state.handles==h and reachable_numeric(m)==dict(raw=0,compact=1),'no source identity duplicate or unrelated local8 change')
        rows.append(dict(phase=name,state=m.current_source(),local8=32,old17=a,new17=b,role_path=[r['result']['status']for r in ps],model_bytes=spec_bytes(bank.old.spec)+spec_bytes(bank.new.spec),issue_ms=t,verify_ms=vt,change=change))
        print(seed,rep,name,a,b,flush=True);Path('partial_'+rep+'.json').write_text(json.dumps(rows,indent=2)+'\n')
    step('explicit_context_branch_admitted',16,16,dict(metrics=metrics))
    z=m.write(tuple(Revoke(_receipt(p0))for p0,r in core.body.owner._active.values() if r.event==e.tag+'-event-2'));require(bank.old is old and old.current()and bank.new.retired and z['domain']['invalidated_domains']==(),'selected new-only evidence revocation isolated to new scope')
    step('new_only_source_revoked',16,0,z,True)
    try:bank.confirm_new()
    except ValueError:pass
    else:raise ValueError('missing selected source auto admitted')
    z=m.write(tuple(Write(paired(e.tag+'-event-2','new-only17-'+x,e.partition,e.ids[2],e.target_pred,e.ids[3],e.states[2],e.states[3],place=('lab',e.context,e.time),revision=1),0)for x in ('red','blue')))
    require(old.current()and bank.new.retired and z['domain']['invalidated_domains']==(),'actual reacquisition no automatic new law or local8 change')
    step('source_reacquisition_no_auto_reissue',16,0,z,True);bank.confirm_new();step('explicit_new_scope_requalification',16,16,exact_old=True)
    return dict(seed=seed,rep=rep,fit8=l.fit_count,cal8=l.cal_count,old17_fit=160,old17_cal=64,new_fit=40,new_cal=24,held_old=16,held_new=16,boot_ms=boot,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((287401,'flat'),(287403,'compact')):
        r=run(seed,rep);out.append(r);Path('branched_results.json').write_text(json.dumps(out,indent=2)+'\n')

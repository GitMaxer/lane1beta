"""Cold combined one-source checkpoint across local8, role and context17.
Actual sources/independent guards, no duplicate numeric M.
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
from branched_checkpoint import capture,prepare
from restart import capture as base_capture
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.branch_checkpoint import admit_dormant,cut
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.dormant import Dormant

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
    bank,metrics=bm.commit_branch(candidate,axis=0,categories=(3,));m=Branched(role,bank);rows=[];theta=core.factor.a.theta
    def state(z,expected):
        raw,t=timed(lambda:issue(z,read,f,local,paths,optional));x=json.loads(raw);v=receive(raw,z,read,f,local,paths,optional);require(v['status']=='verified_separate_evidence_only','actual whole current receiver')
        ls=x['body']['domain_hypotheses']['results'];rs=x['body']['optional_law_hypotheses']['results'];ps=x['body']['role_path_resonances'];require(all(y['status']=='hypothesis'for y in ls)and sum(z['result']['status']=='hypothesis'for z in rs[:16])==expected[0] and sum(z['result']['status']=='hypothesis'for z in rs[16:])==expected[1],'actual independent typed counts')
        require([z['result']['status']for z in ps]==['candidate_only','candidate_only','ambiguous_paths'],'actual typed role paths')
        for s,z in zip(ss,ls,strict=True):require(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][8]))<1e-6,'held independent local8')
        for s,z in zip(ss,rs,strict=True):
            if z['result']['status']=='hypothesis':require(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17]))<1e-6,'held independent branch17')
        require(reachable_numeric(m)==dict(raw=0,compact=1),'one actual numeric M')
        return x['body'],t
    def refuse(fn):
        try:fn()
        except (ValueError,TypeError,KeyError):return
        raise ValueError('unsafe unexpected admission')
    def restart(name,exp):
        nonlocal m
        a,t=state(m,exp);g=m.root.body;pre,pm=timed(lambda:base_capture(m.root));cap,cm=timed(lambda:capture(m));require(cap.raw.count(b'"journal":')==1,'one authoritative serialized source journal')
        p,pt=timed(lambda:prepare(cap.raw,expected_sha256=cap.sha256,theta=theta));require(p.core.body.owner.dumps()==g.owner.dumps()and p.core.body._state()==g._state(),'actual source and numeric cut unchanged')
        fresh,am=timed(lambda:p.admit(og,new_guard=ng if exp[1] else None));b,bt=state(fresh,exp);require(type(fresh.bank.new)is Dormant if exp[1]==0 else fresh.bank.new.current(),'active/dormant status preserved')
        require(a['source_reads']==b['source_reads']and a['factor_resonances']==b['factor_resonances']and a['role_path_resonances']==b['role_path_resonances'],'source, factor and role proof exact after cold restart')
        for key in ('domain_hypotheses','optional_law_hypotheses'):
            for u,v in zip(a[key]['results'],b[key]['results'],strict=True):
                require(u['result']==v['result']and u['factual']==v['factual']and u['blue']==v['blue']and u['yellow']==v['yellow'],'local and optional semantic parity after cold restart')
        require(reachable_numeric(fresh)==dict(raw=0,compact=1),'combined restore duplicated numeric M')
        rows.append(dict(phase=name,state=fresh.current_source(),source_cut=cut(g),local8=32,old17=exp[0],new17=exp[1],role_path=['candidate_only','candidate_only','ambiguous_paths'],core_bytes=len(pre.raw),checkpoint_bytes=len(cap.raw),increment_bytes=len(cap.raw)-len(pre.raw),core_capture_ms=pm,combined_capture_ms=cm,prepare_ms=pt,admit_ms=am,pre_read_ms=t,post_read_ms=bt,one_numeric_M=True))
        m=fresh;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,exp,rows[-1]['increment_bytes'],flush=True)
    restart('active_cold',(16,16));g=m.root.body
    z=m.write(tuple(Revoke(_receipt(p0))for p0,r in g.owner._active.values() if r.event==e.tag+'-event-2'));require(m.bank.old.current()and m.bank.new.retired and z['domain']['invalidated_domains']==(),'actual selected new-only source withdrawal')
    restart('inactive_cold',(16,0));refuse(lambda:admit_dormant(m.bank,ng));g=m.root.body
    z=m.write(tuple(Write(paired(e.tag+'-event-2','new-only17-'+x,e.partition,e.ids[2],e.target_pred,e.ids[3],e.states[2],e.states[3],place=('lab',e.context,e.time),revision=1),0)for x in ('red','blue')));require(m.bank.old.current()and m.bank.new.retired and z['domain']['invalidated_domains']==(),'actual reacquisition no auto activation')
    a,_=state(m,(16,0));admit_dormant(m.bank,ng);state(m,(16,16));restart('explicit_requalified_cold',(16,16))
    return dict(seed=seed,rep=rep,fit8=l.fit_count,cal8=l.cal_count,old17_fit=160,old17_cal=64,new_fit=40,new_cal=24,held_old=16,held_new=16,boot_ms=boot,rows=rows)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287731,'flat'),(287737,'compact'))
    for seed,rep in pairs:
        r=run(seed,rep);Path('branched_checkpoint_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')

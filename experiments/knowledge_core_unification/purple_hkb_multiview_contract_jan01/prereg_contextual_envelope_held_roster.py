"""One actual M/core local8 + role path + overlapping context17 registry.
Independent region world uses only feature17 events, IDs predeclared. Actual
selected region withdrawal and observed overlap never alter local8/role path.
"""
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify,alpha_of
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import select,spec_bytes
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops as local_prefix
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import selected,PACK_BUILD_WORKSPACE
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import PackedLaw
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.region_bank import Region
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.overlap_registry import OverlapRegistry
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import ops,member,make
from source34 import build,panel,bridge_write,scope_key,RBRIDGE,SCOPE_IN
from fixture import combined
from role_coordinator import RolePathCoordinator
from bench29 import reachable_numeric
from contextual_envelope import Contextual,issue,receive

def run(seed,rep):
    start=time.perf_counter();rw=World(seed+90000);base_metadata=World(seed);blocked={s.cell for s in base_metadata.fit[:280]+base_metadata.cal[:80]};A=Region(((0,(0,1,2)),(1,(0,1,2))));B=Region(((0,(1,2,3)),(1,(1,2,3))));regions=(A,B)
    def area(s):return(A.contains(s.cell),B.contains(s.cell))
    def rename(s):return replace(s,tag='ov-'+str(seed)+'-'+s.tag,ids=tuple('ov-'+str(seed)+'-'+x for x in s.ids),states=tuple({17:x[17]}for x in s.states))
    def authored(s,i):
        x=np.asarray(s.states[2][17]);a=alpha_of(x,s.states[3][17]);require(a is not None,'authored baseline field');z=a+(.06 if i==0 else -.06);require(0<z<1,'authored bounded field');return replace(s,states=(*s.states[:3],{17:tuple(map(float,(1-z)*x+z*np.roll(x,1))) }))
    def ex(i,ls):return [authored(rename(s),i)for s in ls if s.cell not in blocked and area(s)==((True,False)if i==0 else(False,True))]
    af,ac,bf,bc=ex(0,rw.fit)[:100],ex(0,rw.cal)[:24],ex(1,rw.fit)[:100],ex(1,rw.cal)[:24];ha,hb=ex(0,rw.held),ex(1,rw.held);go,gn,h0,h1=ha[:20],hb[:20],ha[20:28],hb[20:28];hov=[rename(s)for s in rw.held if s.cell not in blocked and area(s)==(True,True)][:8];hout=[rename(s)for s in rw.held if s.cell not in blocked and area(s)==(False,False)][:4];ss=h0+h1+hov+hout
    require(min(map(len,(af,bf)))==100 and min(map(len,(ac,bc)))==24 and tuple(map(len,(go,gn,h0,h1,hov,hout)))==(20,20,8,8,8,4),'locked region source metadata')
    anchors=tuple(sorted({i for s in af+ac+bf+bc+ss for i in s.ids}));packets=tuple(op.packet for xs,p in ((af,'A-fit'),(ac,'A-cal'),(bf,'B-fit'),(bc,'B-cal'))for s in xs for op in ops(s,p))
    fw=build(80601);initial_sources=6*(280+80)+len(packets)+len(fw['body'].owner._journal);future_upper=4*(8+len(ss))+32;require(initial_sources+future_upper<=4096,'locked source cap incl subsequent held prefixes and actual mutations');lw,fw,core,l=combined(seed,rep=rep,factor_world=fw,extra_anchors=anchors,extra_packets=packets,held_anchor_limit=32,fit_limit=280,cal_limit=80);role=RolePathCoordinator(core);obs=core.domains.actual;h=core.domains.state.handles;active=core.domains.active();ls=[s for s in lw.held[:32] if slot(s.cell)in active][:8];require(len(ls)==8,'actual local8 held metadata');local=tuple((request(s),8)for s in ls);q=tuple((request(s),17)for s in ss)
    # Prefix acquisition and actual semantic role B source. All single source CAS.
    z=role.write(tuple(bridge_write(fw,RBRIDGE[1],'actual-bridge-B')));require(z['domain']['invalidated_domains']==()and core.domains.state.handles==h,'role-only actual update')
    z=role.write(local_prefix(ls,'held-local8'));require(core.domains.state.handles==h,'local8 independent held prefixes')
    for i in range(0,len(ss),8):
        z=role.write(tuple(op for s in ss[i:i+8]for op in prefix_ops(s)));require(core.domains.state.handles==h,'region17-only prefix preserves local8')
    def model(fit,cal):
        m=tuple(sorted(map(member,fit+cal)));q,d=selected(obs,17,m,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);x,y=d['fit'];a,b=d['validate'];s,p=select('rule',x,y,a,b,seed,byte_cap=4096);require(s is not None and p['admitted'],'actual independently qualified region');return PackedLaw._build(obs,17,m,s)
    a,b=model(af,ac),model(bf,bc);guard=KnowledgeBody('integrated-overlap-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);rw.install(guard,go,(0,1,2),'A-guard');rw.install(guard,gn,(0,1,2),'B-guard');gobs=make(guard,seed+1,'flat');ga=Guard.make(gobs,tuple(sorted(map(member,go))),17);gb=Guard.make(gobs,tuple(sorted(map(member,gn))),17);registry,metrics=OverlapRegistry.admit((a,b),regions,(ga,gb));m=Contextual(role,registry)
    truth=KnowledgeBody('integrated-overlap-held-'+str(seed),sorted({i for s in h0+h1 for i in s.ids}),SCHEMA,deep_limit=4096);rw.install(truth,h0+h1,(2,),'independent-actual-target');ys=[]
    for s in h0+h1:
        y=qualify(truth,member(s));require(y is not None and 17 in y.after,'independent actual region truth');ys.append(np.array(y.after[17][1]))
    p=panel(fw);paths=(p['A'],p['B'],p['ambiguous_roles']);f=(paths[0].cues[0],);read=(_probe(scope_key(fw['tag'],RBRIDGE[0],SCOPE_IN)).wire(),);rows=[];prior=None;old=None
    def step(name,exp):
        nonlocal prior,old
        t=time.perf_counter();raw=issue(m,read,f,local,paths,q);ms=(time.perf_counter()-t)*1000;require(receive(raw,m,read,f,local,paths,q)['status']=='verified_separate_evidence_only','complete cross-colour receiver');x=json.loads(raw);v=x['body'];rs=v['context_regions']['results'];cs=tuple(sum(z['status']==s for z in rs)for s in ('hypothesis','ambiguous_regions','ambiguous_regions_with_unqualified_candidate','observed_fact','outside_declared_regions','stale_or_unqualified_enrollment'));require(cs==exp,'explicit context statuses')
        require([z['result']['status']for z in v['role_path_resonances']]==['candidate_only','candidate_only','ambiguous_paths'],'independent role proof');lr=v['domain_hypotheses']['results'];require(all(z['status']=='hypothesis'for z in lr),'independent local8 all correct')
        for s,z in zip(ls,lr,strict=True):require(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][8]))<1e-6,'actual local8 held field')
        for y,z in zip(ys,rs[:16],strict=True):
            if z['status']=='hypothesis':require(np.max(np.abs(np.asarray(z['chosen']['result']['weights'])-y))<1e-6,'actual independently sourced context17 held field')
        if old is None:old=rs[:8]
        else:require(rs[:8]==old,'old exclusive context rows exact')
        require(core.domains.state.handles==h and reachable_numeric(m)==dict(raw=0,compact=1),'no unrelated domain mutation or duplicate M')
        for z in rs[16:24]:
            if z['status'].startswith('ambiguous'):require(z['chosen']is None and len(z['candidates'])==2,'no collapsed hypotheses')
        # Attempt to forge a chosen result inside an ambiguous source cut; receiver refuses even after rehash.
        z=next((k for k,y in enumerate(rs)if y['status'].startswith('ambiguous')),None)
        if z is not None:
            fake=json.loads(raw);r0=fake['body']['context_regions']['results'][z];r0['chosen']=r0['candidates'][0]['evidence'];fake['evidence_sha256']=sha256(encode(fake['body'])).hexdigest();require(receive(encode(fake),m,read,f,local,paths,q)['status']!='verified_separate_evidence_only','forged ambiguity resolution refused')
        rows.append(dict(phase=name,state=m.current_source(),local8=8,context_counts=cs,role=['candidate_only','candidate_only','ambiguous_paths'],wire_bytes=len(raw),issue_ms=ms));prior=raw;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,cs,flush=True)
    def write(batch):
        n=len(core.body.owner._journal);z=m.write(tuple(batch));require(z['actual_receipt_mutations']==len(batch)and len(core.body.owner._journal)==n+len(batch)and z['domain']['invalidated_domains']==()and receive(prior,m,read,f,local,paths,q)['status']=='stale_or_wrong_cut','one source CAS, local8 unchanged, stale receipt refused');return z
    step('two_contexts_overlap',(16,8,0,0,4,0));s=authored(hov[0],0);write(tuple(Write(paired(s.tag+'-event-2','new-observed-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for x in ('red','blue')));step('independent_observed_target',(16,7,0,1,4,0))
    s=bf[0];write(tuple(Revoke(_receipt(p0))for p0,z in core.body.owner._active.values() if z.event==s.tag+'-event-2'));require(registry.laws[0].current()and registry.laws[1].retired,'actual local selected revoke');step('B_retired_no_false_resolution',(8,0,7,1,4,8))
    write(tuple(Write(paired(s.tag+'-event-2','B-fit-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for x in ('red','blue')));require(registry.laws[0].current()and registry.laws[1].retired,'actual source restore no automatic admission');step('B_source_restored_no_auto',(8,0,7,1,4,8));registry.confirm(1,gb);step('B_explicit_requalification',(16,7,0,1,4,0))
    return dict(seed=seed,rep=rep,fit8=l.fit_count,cal8=l.cal_count,fitA=len(af),calA=len(ac),fitB=len(bf),calB=len(bc),role_fixture=80601,actual_initial_feature17_packets=len(packets),initial_sources=initial_sources,future_source_upper=future_upper,model_bytes=sum(spec_bytes(l.spec)for l in registry.laws),guards=metrics,rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287771,'flat'),(287773,'compact'))
    for seed,rep in pairs:
        x=run(seed,rep);Path('contextual_envelope_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

"""Actual feature-specific collision localization vs original full-tape refusal.
Homonymous categorical cells with disjoint features, exact-agree duplicate,
conflicting duplicate and cross-partition duplicate; no source fact erased.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify,alpha_of
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_training_enrollment_jan01.bench_consolidation import ops,member,make
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .view import View,FEATURES
from .law import Law,issue
from .delta import update as local_update

def run(seed,rep,incremental=False):
    start=time.perf_counter();w=World(seed);s0,s1,s2,s3=w.fit[:4]
    def rename(s,label,feature=17,part=None,shift=0.):
        states=tuple({feature:v[feature]}for v in s.states)
        if shift:
            x=np.asarray(states[2][feature]);a=alpha_of(x,states[3][feature]);require(a is not None and 0<a+shift<1,'authored conflicting field bounded');states=(*states[:3],{feature:tuple(map(float,(1-a-shift)*x+(a+shift)*np.roll(x,1)))})
        return replace(s,tag=label+'-'+s.tag,ids=tuple(label+'-'+q for q in s.ids),states=states,partition=s.partition if part is None else part)
    a0=replace(s0,states=tuple({8:v[8]}for v in s0.states));fit=[a0]+w.fit[1:];disjoint=rename(s0,'disjoint');conflict=rename(s1,'conflict',shift=.12);agree=rename(s2,'agree');leak=rename(s3,'crosspartition',part='validate');probe=rename(s1,'collision-probe',part='validate');ss=w.held[24:40];gu=w.held[:24]
    src=KnowledgeBody('feature-local-collision-'+str(seed),sorted({i for s in fit+w.cal+ss+[disjoint,conflict,agree,leak,probe]for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,fit,(0,1,2),'fit');w.install(src,w.cal,(0,1,2),'cal');normal=make(src,seed,rep);g=normal.body;require(normal.status().law_ready,'ordinary no duplicate baseline');v=View(g)
    # Compare exact source roots, retained unique sample arrays and groups to
    # the existing original tape before any duplicated categorical coordinate.
    for i,f in enumerate(FEATURES):require(v.stamps[i].semantic==normal.tape.roots_for(f)[0]and v.stamps[i].provenance==normal.tape.roots_for(f)[1],'exact no-duplicate baseline feature roots')
    guard=KnowledgeBody('collision-independent-guard-'+str(seed),sorted({i for s in gu for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,gu,(0,1,2),'independent-guard');go=make(guard,seed+1,'flat');guards={f:Guard.make(go,tuple(sorted(map(member,gu))),f)for f in(8,17)}
    laws={};reports={}
    for f,fam in ((8,'tt'),(17,'rule')):laws[f],reports[f]=Law.train(v,f,guards[f],fam,seed)
    truth=KnowledgeBody('collision-independent-held-'+str(seed),sorted({i for s in ss for i in s.ids}),SCHEMA,deep_limit=4096);w.install(truth,ss,(2,),'independent-held-target');truth_rows={f:[]for f in(8,17)}
    for s in ss:
        q=qualify(truth,member(s));require(q is not None,'actual independent truth source')
        for f in(8,17):truth_rows[f].append(np.asarray(q.after[f][1]))
    qs={f:tuple((request(s),f)for s in ss)for f in(8,17)};rows=[];prior8=None;orig8=laws[8];origstamp=v.stamps[FEATURES.index(8)];orig8digest=orig8.digest
    def write(batch):
        nonlocal v
        old=v;n=len(src._journal);change,state=normal.write(tuple(batch));require(len(src._journal)==n+len(batch),'one actual current source transaction');tr=g.transition;metrics={}
        if incremental:
            new,metrics=local_update(old,tr);t=time.perf_counter();cold=View(g);metrics['independent_cold_ms']=(time.perf_counter()-t)*1000;require(new.exact(cold),'local feature-cell update differs from complete independent current rebuild');metrics['exact_cold_parity']=True
        else:new=View(g)
        d={str(f):l.advance(new,tr)for f,l in laws.items()};require(len(src._journal)==n+len(batch),'derived collision access never writes source');v=new;return dict(actual_writes=len(batch),ordinary_status=state.status,ordinary_reason=state.reason,feature_updates=d,local_metrics=metrics)
    # Actual held prefix sources, no held target in fitted owner.
    for i in range(0,len(ss),8):write(tuple(op for s in ss[i:i+8]for op in prefix_ops(s)))
    write(prefix_ops(probe));require(normal.status().law_ready and laws[8].current()and laws[17].current(),'unrelated true prefix acquisition')
    def step(name,exp17,coll,mutation=None):
        nonlocal prior8
        t=time.perf_counter();actual={f:json.loads(issue(v,laws[f],qs[f])) for f in (8,17)};ms=(time.perf_counter()-t)*1000
        for f,e in ((8,16),(17,exp17)):
            q=actual[f]['results'];require(sum(z['result']['status']=='hypothesis'for z in q)==e,'typed current access count');err=[]
            for z,y in zip(q,truth_rows[f],strict=True):
                if z['result']['status']=='hypothesis':err.append(float(np.max(np.abs(np.asarray(z['result']['weights'])-y))))
            require(not err or max(err)<1e-6,'actual independent held field exact')
        a=actual[8]['results'];require(orig8 is laws[8]and orig8.current()and orig8.digest==orig8digest and v.stamps[0]==origstamp,'unrelated feature8 exact access and proof')
        if prior8 is None:prior8=a
        else:require(a==prior8,'unrelated feature8 exact row/model/source proof')
        c=v.collision(17,s1.cell);require((c[0]if c else None)==coll,'typed explicit collision classification');probe_result=json.loads(issue(v,laws[17],((request(probe),17),)))['results'][0];observed=json.loads(issue(v,laws[17],((request(s1),17),)))['results'][0]
        if c:require(probe_result['result']['status']=='feature_cell_quarantined'and probe_result['collision'] is not None and observed['result']['status']=='observed_fact','collision refusal does not erase actual observations')
        rows.append(dict(phase=name,state=g._state(),feature8=16,feature17=exp17,unique_counts=[x.count for x in v.stamps],collision_counts=[len(x)for x in v.collisions],collision_roster=[[(k,z[0],len(z[1]))for k,z in sorted(x.items())]for x in v.collisions],ordinary_status=normal.status().status,ordinary_reason=normal.status().reason,probe_status=probe_result['result']['status'],actual_target_status=observed['result']['status'],feature8_digest=orig8digest,ms=ms,mutation=mutation));Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,exp17,rows[-1]['collision_counts'],normal.status().status,flush=True)
    step('initial_no_duplicate',16,None)
    d=write(ops(disjoint,'separate-feature17'));require(not normal.status().law_ready and v.collision(17,s0.cell)is None and v.stamps[0]==origstamp and laws[17].retired,'ordinary global refusal; actual disjoint feature-cell preserved');step('disjoint_feature_same_cell',0,None,d);laws[17]=laws[17].confirm(v,guards[17]);step('explicit_new_feature17_recal',16,None)
    d=write(ops(conflict,'separate-conflict'));require(laws[17].retired and v.collision(17,s1.cell)[0]=='duplicate_conflict','separate conflicting same-feature source');step('same_feature_conflict',0,'duplicate_conflict',d)
    # Fresh actual fit using unique cells only, independent guard still fixed.
    laws[17],rr=Law.train(v,17,guards[17],'rule',seed+1);step('refit_quarantines_only_conflicting_cell',16,'duplicate_conflict',dict(report=rr))
    d=write(ops(agree,'separate-agree'));require(laws[17].retired and v.collision(17,s2.cell)[0]=='duplicate_agree','equal-valued distinct sources are not silently double counted');step('same_value_duplicate',0,'duplicate_conflict',d)
    d=write(ops(leak,'separate-crosspartition'));require(v.collision(17,s3.cell)[0]=='cross_partition_duplicate','same cell fit/cal collision quarantined without relaxing partition firewall');step('cross_partition_duplicate',0,'duplicate_conflict',d)
    laws[17],rr=Law.train(v,17,guards[17],'rule',seed+2);step('refit_all_unique_remaining',16,'duplicate_conflict',dict(report=rr))
    for s,name in ((conflict,'conflict_revoke'),(agree,'agree_revoke'),(leak,'cross_partition_revoke')):
        d=write(tuple(Revoke(_receipt(p))for p,z in src._active.values() if z.event==s.tag+'-event-2'));require(laws[17].retired,'no auto restoration of prior feature access');step(name,0,None,d)
    laws[17]=laws[17].confirm(v,guards[17]);step('explicit_current_requalification',16,None)
    # A same-CAS transient duplicate with changed source but identical final
    # numerical state must not silently preserve touched feature17 access.
    temp=rename(s1,'transient',shift=.10); # use existing reserved conflict ids instead to retain exact source anchor policy
    temp=replace(temp,ids=conflict.ids,tag='transient-'+conflict.tag)
    clone=KnowledgeBody.loads(src.dumps());packet=paired(temp.tag+'-event-2','transient-only-red','fit',temp.ids[2],temp.target_pred,temp.ids[3],temp.states[2],temp.states[3],place=('lab',temp.context,temp.time));rec=clone.write(packet,expected_prior=None).receipt;oldcut=g._state();d=write((Write(packet,None),Revoke(rec)));require(g._state()[1:]==oldcut[1:] and laws[17].retired,'transient actual feature17 write revoke no silent access revival');step('same_CAS_transient_feature17',0,None,d);laws[17]=laws[17].confirm(v,guards[17]);step('explicit_after_transient',16,None)
    return dict(seed=seed,rep=rep,incremental=incremental,fit8=480,cal8=128,initial_fit17=479,cal17=128,held=16,ordinary_baseline='current then global refusal on any duplicate',rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='delta'),)if len(sys.argv)>1 else ((287781,'flat',False),(287783,'compact',True))
    for seed,rep,incremental in pairs:
        x=run(seed,rep,incremental);Path('feature_collision_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

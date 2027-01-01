"""Actual boundary where one lost calibration cell blocks access. Exact
independently corroborated equality may restore ONE design row, preserving
all source receipts and no confidence multiplier. Conflicts/leakage refuse.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify,alpha_of
from ..purple_hkb_public_interface_jan01.interface import Revoke
from ..purple_hkb_training_enrollment_jan01.bench_consolidation import ops,member,make
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .view import View
from .delta import update
from .law import Law,issue

def run(seed,rep):
    start=time.perf_counter();w=World(seed);fit=w.fit[:240];cal=w.cal[:12];s=cal[0]
    def dup(label,shift=0.,part=None):
        st=tuple({17:x[17]}for x in s.states)
        if shift:
            x=np.asarray(st[2][17]);a=alpha_of(x,st[3][17]);require(a is not None and 0<a+shift<1,'authored conflicting field bounded');st=(*st[:3],{17:tuple(map(float,(1-a-shift)*x+(a+shift)*np.roll(x,1)))})
        return replace(s,tag=label+'-'+s.tag,ids=tuple(label+'-'+q for q in s.ids),states=st,partition=s.partition if part is None else part)
    agree=dup('agree-independent');conflict=dup('conflict-independent',.13);samegroup=dup('agree-shared-group');cross=dup('agree-cross-partition',part='fit');held=w.held[24:40];gu=w.held[:24]
    src=KnowledgeBody('consensus-'+str(seed),sorted({i for z in fit+cal+held+[agree,conflict,samegroup,cross]for i in z.ids}),SCHEMA,deep_limit=4096);w.install(src,fit,(0,1,2),'fit');w.install(src,cal,(0,1,2),'cal');normal=make(src,seed,rep);g=normal.body;strict=View(g);exact=View(g,mode='exact_consensus');require(strict.stamps==exact.stamps,'same no-duplicate baseline')
    guard=KnowledgeBody('consensus-guard-'+str(seed),sorted({i for z in gu for i in z.ids}),SCHEMA,deep_limit=4096);w.install(guard,gu,(0,1,2),'independent-guard');go=make(guard,seed+1,'flat');guards={f:Guard.make(go,tuple(sorted(map(member,gu))),f)for f in(8,17)}
    f8,_=Law.train(strict,8,guards[8],'tt',seed);a,_=Law.train(strict,17,guards[17],'rule',seed);b,_=Law.train(exact,17,guards[17],'rule',seed);base_sem=exact.stamps[1].semantic;base_prov=exact.stamps[1].provenance;base8=strict.stamps[0];old8=f8.digest
    truth=KnowledgeBody('consensus-held-'+str(seed),sorted({i for z in held for i in z.ids}),SCHEMA,deep_limit=4096);w.install(truth,held,(2,),'independent-held-target');truth_rows={f:[]for f in(8,17)}
    for z in held:
        t=qualify(truth,member(z));require(t is not None,'actual held truth receipt')
        for f in (8,17):truth_rows[f].append(np.asarray(t.after[f][1]))
    qs={f:tuple((request(z),f)for z in held)for f in(8,17)};rows=[];prior8=None
    def write(batch):
        nonlocal strict,exact
        n=len(src._journal);change,state=normal.write(tuple(batch));require(len(src._journal)==n+len(batch),'one actual source CAS');tr=g.transition;v,sm=update(strict,tr);z,em=update(exact,tr);require(v.exact(View(g))and z.exact(View(g,mode='exact_consensus')),'independent full exact source proof parity');updates=(f8.advance(v,tr),a.advance(v,tr),b.advance(z,tr));strict,exact=v,z;require(len(src._journal)==n+len(batch),'delegated views never write source');return dict(mutations=len(batch),strict_delta=sm,consensus_delta=em,updates=updates,ordinary=state.status,ordinary_reason=state.reason)
    for i in range(0,len(held),8):write(tuple(op for z in held[i:i+8]for op in prefix_ops(z)))
    def count(view):return len(view.arrays(17)[0]['validate'][0])
    def refused(view):
        try:Law.train(view,17,guards[17],'rule',seed)
        except ValueError:return True
        raise ValueError('unexpected unsafe fit/cal admission')
    def step(name,expA,expB,sc,ec,mutation=None):
        nonlocal prior8
        t=time.perf_counter();v=[]
        for view,law,f,expected in ((strict,f8,8,16),(strict,a,17,expA),(exact,b,17,expB)):
            raw=json.loads(issue(view,law,qs[f]))['results'];require(sum(z['result']['status']=='hypothesis'for z in raw)==expected,'actual typed access count')
            for z,y in zip(raw,truth_rows[f],strict=True):
                if z['result']['status']=='hypothesis':require(np.max(np.abs(np.asarray(z['result']['weights'])-y))<1e-6,'exact independent actual held field')
            v.append(raw)
        require(strict.stamps[0]==exact.stamps[0]==base8 and f8.current()and f8.digest==old8,'unrelated actual feature8 exact retained')
        if prior8 is None:prior8=v[0]
        else:require(prior8==v[0],'exact old feature8 rows retained')
        d0=strict.collision(17,s.cell);d1=exact.collision(17,s.cell);require((d0[0]if d0 else None)==sc and (d1[0]if d1 else None)==ec,'typed same-cell evidence classification')
        rows.append(dict(phase=name,state=g._state(),feature8=16,strict=expA,consensus=expB,strict_cal=count(strict),consensus_cal=count(exact),strict_status=sc,consensus_status=ec,distinct_receipts=len(d1[1])if d1 else 1,strict_sem=strict.stamps[1].semantic.hex(),consensus_sem=exact.stamps[1].semantic.hex(),consensus_prov=exact.stamps[1].provenance.hex(),elapsed_ms=(time.perf_counter()-t)*1000,mutation=mutation));Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,expA,expB,count(strict),count(exact),flush=True)
    def revoke(z):return write(tuple(Revoke(_receipt(p))for p,r in src._active.values() if r.event==z.tag+'-event-2'))
    step('initial',16,16,None,None)
    z=write(ops(agree,'agree-independent'));require(a.retired and b.retired and count(strict)==11 and count(exact)==12 and exact.stamps[1].semantic==base_sem and exact.stamps[1].provenance!=base_prov,'same numeric sample, separate complete actual provenance; no auto revival');require(refused(strict),'strict independent calibration count11 refuses');step('exact_agree_requires_fresh_guard',0,0,'duplicate_agree','duplicate_agree_consensus',z);b=b.confirm(exact,guards[17]);step('consensus_one_row_explicit_requal',0,16,'duplicate_agree','duplicate_agree_consensus')
    z=write(ops(conflict,'conflict-independent'));require(b.retired and refused(strict)and refused(exact),'conflicting actual source cannot be averaged');step('conflicting_duplicate_refuses',0,0,'duplicate_conflict','duplicate_conflict',z);z=revoke(conflict);require(b.retired,'no auto restoration');step('conflict_revoke_still_dormant',0,0,'duplicate_agree','duplicate_agree_consensus',z);b=b.confirm(exact,guards[17]);step('explicit_after_conflict',0,16,'duplicate_agree','duplicate_agree_consensus')
    z=write(ops(samegroup,'cal'));require(b.retired and refused(exact),'group-overlap cannot claim independent consensus');step('shared_group_duplicate_refuses',0,0,'duplicate_agree','duplicate_agree',z);z=revoke(samegroup);b=b.confirm(exact,guards[17]);step('explicit_after_shared_group',0,16,'duplicate_agree','duplicate_agree_consensus',z)
    z=write(ops(cross,'cross-fit'));require(b.retired and refused(exact),'same feature cross partition refuses even equal');step('cross_partition_duplicate_refuses',0,0,'cross_partition_duplicate','cross_partition_duplicate',z);z=revoke(cross);b=b.confirm(exact,guards[17]);step('explicit_after_cross_partition',0,16,'duplicate_agree','duplicate_agree_consensus',z)
    return dict(seed=seed,rep=rep,fit=240,cal=12,held=16,rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287791,'flat'),(287793,'compact'))
    for seed,rep in pairs:
        x=run(seed,rep);Path('consensus_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')

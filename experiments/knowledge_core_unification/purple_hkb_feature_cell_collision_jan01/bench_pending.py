"""Actual source-only typed enrollment remains pinned while geometry is
pending; no hypothesis in pending, resume original explicit budget without
replaying source or automatically reviving withdrawn access.
"""
from pathlib import Path
import json,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify
from ..purple_hkb_training_enrollment_jan01.bench_consolidation import ops,member,make
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .view import View
from .delta import update,resume_geometry
from .scoped import ScopedAccess,resume_geometry as scope_resume
from .enrolled import EnrolledLaw
from .law import issue

def run(seed,rep):
    w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];held=w.held[24:40];src=KnowledgeBody('pending-enrolled-'+str(seed),sorted({i for s in f+c+held for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');normal=make(src,seed,rep);g=normal.body;root=View(g);scope=ScopedAccess(root,'lab');go=KnowledgeBody('pending-enrolled-guard-'+str(seed),sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');guard=Guard.make(make(go,seed+1,'flat'),tuple(sorted(map(member,guard_s))),17);law,_=EnrolledLaw.train(scope,17,guard,'rule',seed);old=law.digest;old_mask=law.selection.cells.raw
    truth=KnowledgeBody('pending-enrolled-held-'+str(seed),sorted({i for s in held for i in s.ids}),SCHEMA,deep_limit=4096);w.install(truth,held,(2,),'independent-held-target');ys=[np.asarray(qualify(truth,member(s)).after[17][1])for s in held];qs=tuple((request(s),17)for s in held)
    def write(batch):
        nonlocal root,scope
        n=len(src._journal);change,state=normal.write(tuple(batch));require(len(src._journal)==n+len(batch),'one actual CAS');tr=g.transition;new,metrics=update(root,tr);nv=ScopedAccess(new,'lab');z=law.advance(nv,tr);root,scope=new,nv;require(len(src._journal)==n+len(batch),'derived access no source replay');return change,z
    for i in range(0,len(held),8):write(tuple(op for s in held[i:i+8]for op in prefix_ops(s)))
    prior=json.loads(issue(scope,law,qs))['results'];require(all(z['result']['status']=='hypothesis'for z in prior),'initial actual held source hypotheses')
    for z,y in zip(prior,ys,strict=True):require(np.max(np.abs(np.asarray(z['result']['weights'])-y))<1e-6,'initial actual field exact')
    original=g.combined_budget;cap=g.allocation()['combined'];g.combined_budget=cap;n=len(src._journal);s=held[0];batch=tuple(x for x in ops(s,'actual-observed-pending')[-2:]);change,z=write(batch);require(g._state()[1]is None and change.status=='source_committed_memory_pending'and len(src._journal)==n+2,'actual hard cap source commits geometry pending')
    require(law.source_current()and not law.current()and not law.retired and law.digest==old and law.selection.cells.raw==old_mask,'pending geometry suspends but does not retire unchanged selected access');p=json.loads(issue(scope,law,qs))['results'];require(all(x['result']['status']=='pending_memory' for x in p)and p[0]['factual']['status']=='observed','actual source fact remains visible, no pending numerical hypothesis')
    state=g._state();n=len(src._journal);r=g.resume(budget=original);require(g._state()[1]is not None and g._state()[0]==state[0]and g._state()[2]==state[2]and len(src._journal)==n,'explicit original budget geometry resume no source replay');new=resume_geometry(root);nv=scope_resume(scope,new);z=law.resume_geometry(nv);require(new.exact(View(g))and law.current()and law.digest==old and law.selection.cells.raw==old_mask,'same exact selected proof resumed');root,scope=new,nv;after=json.loads(issue(scope,law,qs))['results'];require(after[0]['result']['status']=='observed_fact'and after[1:]==prior[1:],'new observed target and exact 15 unaffected hypotheses after resume')
    return dict(seed=seed,rep=rep,initial_16=True,pending_status=change.status,cap=cap,original_explicit_resume_budget=original,pending_source_fact=p[0]['factual']['status'],pending_hypothesis_count=sum(x['result']['status']=='hypothesis'for x in p),old_digest_retained=True,resumed_status=r.status,resumed_observed=1,resumed_exact_unrelated_hypotheses=15,actual_source_mutations=2,resume_source_mutations=0,resume_access=z)
if __name__=='__main__':
 import sys
 pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else((287851,'flat'),(287853,'compact'))
 for seed,rep in pairs:
  x=run(seed,rep);Path('pending_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n');print(seed,rep,x['resumed_status'],flush=True)

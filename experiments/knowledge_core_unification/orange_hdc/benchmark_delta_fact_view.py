import json,sys,time,dataclasses
from pathlib import Path
import proposal as p
from benchmark_prepared_fact_view import actual,synthetic
from delta_fact_view import DeltaFactView
def events(facts,queries):
    values=list(facts._obs.values());a=values[0].giver;b=values[1].giver;c=values[2].giver
    conflict=dataclasses.replace(b,occurrence_id=b.occurrence_id+'-opposing',role='receiver')
    revision=dataclasses.replace(c,occurrence_id=c.occurrence_id+'-revision',revision=c.revision+1)
    o=values[-1];rows=tuple(dataclasses.replace(r,source_id='new-independent-delta-observation',occurrence_id='new-delta-'+r.role,raw=r.raw+b' independent add',revision=0)for r in o.receipts)
    newobs=p.FactObservation('new-delta-annotation','new-independent-group',*rows,'positive')
    q=queries[0][0];qconf=dataclasses.replace(q,occurrence_id=q.occurrence_id+'-delta-conflict',role='receiver'if q.role=='giver'else 'giver')
    return [('fact_revoke',a.occurrence_id),('fact_add',conflict),('fact_revoke',conflict.occurrence_id),('fact_add',revision)]+[('fact_add',r)for r in rows]+[('observe',newobs),('query_add',qconf),('query_revoke',qconf.occurrence_id),('fact_revoke',a.occurrence_id)]
def compare(a,b,queries):
    assert dict(a.snapshot.strict.view.slots)==dict(b.snapshot.strict.view.slots)
    for r in queries:
        x=a.qualify(*r);y=b.qualify(*r);ref=a.snapshot.facts._qualify(a.snapshot.query,*r);assert x==y==ref
def run(q,f,queries,kind,seed):
    a=DeltaFactView(f,q,incremental=True);b=DeltaFactView(f,q,incremental=False)
    steps=[];subset=queries[:2];compare(a,b,subset)
    for i,(op,v)in enumerate(events(f,queries)):
        if i%2:
            t=time.perf_counter();y=b.apply(op,v);old=time.perf_counter()-t;t=time.perf_counter();x=a.apply(op,v);new=time.perf_counter()-t
        else:
            t=time.perf_counter();x=a.apply(op,v);new=time.perf_counter()-t;t=time.perf_counter();y=b.apply(op,v);old=time.perf_counter()-t
        assert x==y and dict(a.snapshot.strict.view.slots)==dict(b.snapshot.strict.view.slots)
        steps.append(dict(kind=op,full_rebuild_s=old,delta_s=new,**x))
    compare(a,b,subset)
    return dict(kind=kind,seed=seed,initial_facts=len(f._obs),steps=steps,exact_slot_map_every_step=True,exact_original_queries=2*len(subset),full_s=sum(r['full_rebuild_s']for r in steps),delta_s=sum(r['delta_s']for r in steps))
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=dict(status='in_progress',rows=[])
    def save():dest.write_text(json.dumps(out,indent=2)+'\n')
    out['rows'].append(run(*actual(),'actual_shared_panel',16201));save()
    for seed in(16201,16203):
     for n in(64,256,512):
      out['rows'].append(run(*synthetic(n,seed),'synthetic',seed));save()
    out['status']='complete';save()

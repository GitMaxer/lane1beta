import json,sys,random,dataclasses
from pathlib import Path
import proposal as p
from benchmark_prepared_fact_view import actual,synthetic
from delta_fact_view import DeltaFactView
from memo_fact_pin import pins
def attempt(a,b,op,v,fault=False):
    old0=a.snapshot;old1=b.snapshot
    def call(x):
        try:return 'ok',x.apply(op,v,fault=fault)
        except (ValueError,RuntimeError)as e:return 'refuse',type(e).__name__
    x=call(a);y=call(b);assert x==y
    assert dict(a.snapshot.strict.view.slots)==dict(b.snapshot.strict.view.slots)
    if x[0]=='refuse' or x[1]['status']=='noop':
        assert a.snapshot is old0 and b.snapshot is old1;old0.check();old1.check()
    return x
def run(q,f,queries,kind,seed):
    root=pins(f,q);a=DeltaFactView(f,q);b=DeltaFactView(f,q,incremental=False);rng=random.Random(seed);seen=[];exact=0;events=[]
    o=next(iter(a.snapshot.facts._obs.values()))
    for i in range(12):
        alias=p.FactObservation(f'alias-{seed}-{i}',o.group,*o.receipts,o.status)
        ret=attempt(a,b,'observe',alias);assert ret[1]['affected_annotations']==1
        events.append(dict(step='same-source-alias',status=ret[1]['status']))
    r=o.giver;conf=dataclasses.replace(r,occurrence_id=f'fanout-conflict-{seed}',role='receiver')
    for op,v in [('fact_add',conf),('fact_revoke',conf.occurrence_id),('fact_add',dataclasses.replace(r,occurrence_id=f'fanout-revision-{seed}',revision=r.revision+1))]:
        ret=attempt(a,b,op,v);assert ret[1]['affected_annotations']>=13;events.append(dict(step=op,status=ret[1]['status'],affected=ret[1]['affected_annotations'],slots=ret[1]['affected_slots']))
    for i in range(48):
        s=a.snapshot;mode=rng.randrange(7);fault=i%11==0
        if mode in (0,1,2):
            reg=s.facts.sources if mode!=2 else s.query;rr=list(reg._occ.values());r=rr[rng.randrange(len(rr))]
            role='receiver'if r.role=='giver'else 'giver';new_id=f'stress-{kind}-{seed}-{i}'
            if mode==1:
                revision=reg._source[(r.scope,r.source_id)][0]+1;v=dataclasses.replace(r,occurrence_id=new_id,revision=revision)
            else:v=dataclasses.replace(r,occurrence_id=new_id,role=role,revision=reg._source[(r.scope,r.source_id)][0])
            op='query_add'if mode==2 else 'fact_add'
        elif mode in (3,4):
            reg=s.facts.sources if mode==3 else s.query;v=rng.choice(list(reg._occ));op='fact_revoke'if mode==3 else 'query_revoke'
        elif mode==5:
            o=rng.choice(list(s.facts._obs.values()));v=p.FactObservation(f'stress-observe-{seed}-{i}',o.group,*o.receipts,o.status);op='observe'
        else:op='fact_revoke';v=f'unknown-{seed}-{i}'
        ret=attempt(a,b,op,v,fault)
        query=queries[(i*7)%len(queries)];expected=a.snapshot.facts._qualify(a.snapshot.query,*query)
        assert a.qualify(*query)==b.qualify(*query)==expected;exact+=1
        events.append(dict(step=op,fault=fault,status=ret[0]if ret[0]=='refuse'else ret[1]['status'],affected=ret[1].get('affected_annotations',0)if ret[0]=='ok'else 0))
    return dict(kind=kind,seed=seed,events=events,exact_transition_maps=len(events),exact_original_queries=exact,refusals=sum(e['status']=='refuse'for e in events),old_source_untouched=pins(f,q)==root)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=dict(status='in_progress',rows=[])
    def save():dest.write_text(json.dumps(out,indent=2)+'\n')
    for seed in(16301,16303):
     out['rows'].append(run(*actual(),'actual_shared_panel',seed));save()
     out['rows'].append(run(*synthetic(128,seed),'synthetic',seed));save()
    out['status']='complete';save()

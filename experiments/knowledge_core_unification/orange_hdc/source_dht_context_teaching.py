"""Conditional same-owner extra source-context teacher wave, no new DHT write."""
from native_flat_scope import require,pin
from native_source_dht_return import SourceDHTReturn
from bridge_checkpoint import BridgeCheckpoint
from local_margin_credit import CreditPolicy

def run(core,bridge,ex,witnesses,panel,original):
    train=tuple(panel[:4]);held=tuple(panel[4:]);bound=original['cue_token_bound'];idx={w['episode_id']:bridge.declared[w['source_id']]for w in witnesses}
    gate={}
    for sid in train:
        q=bridge.declared[sid];slots={i for i,z in idx.items()if(z.key,z.context.literal,z.operation)==(q.key,q.context.literal,q.operation)}
        rows=[z for z in bound.get('actual_vote_trace',())if z['source']==sid and not z['prefix']]
        ticks={z['physical_tick']for z in rows if z['vote_count']>0 and slots&set(z['vote_meta'].get('mesh_source_episode_ids',()))}
        mesh=any(z['source']==sid and z['physical_tick']in ticks and z['cue_norm']>0 and slots&set(z['provenance'].get('mesh_source_episode_ids',()))for z in bound.get('actual_mesh_recall_trace',()))
        gate[sid]=bool(ticks and mesh)
    if sum(gate.values())<2:return dict(status='not_admitted',train_only_gate=gate,no_held_fit=True)
    cp=BridgeCheckpoint(core,bridge);root=cp.restore();out={}
    try:
        for mode in ('raw','bound'):
            require(cp.restore()==root,'same exact physical and source checkpoint')
            adapter=SourceDHTReturn(core,bridge,witnesses,mode,True,True);p=CreditPolicy('waterfill',cap=256);lessons=[]
            with adapter.scope():
                for j,sid in enumerate(train):
                    l=ex.teach(sid,1000+j,p);lessons.append(l)
            teacher_trace=dict(preconditions=adapter.preconditions,retrieval=adapter.rows,votes=adapter.vote_rows,mesh=adapter.mesh_rows)
            trained=pin(core)
            results={}
            for name,m,w,e in(('bound','bound',True,True),('stock','stock',False,False)):
                a=SourceDHTReturn(core,bridge,witnesses,m,w,e)
                with a.scope():r=ex.evaluate(train+held,max_tokens=3)
                require(pin(core)==trained,'exact trained post read restore')
                results[name]=dict(evaluations=r,train_correct=sum(r[s]['correct']for s in train),held_correct=sum(r[s]['correct']for s in held),retrieval=a.rows,votes=a.vote_rows,mesh=a.mesh_rows)
            require(cp.restore()==root,'exact same source+owner fork restore')
            out[mode]=dict(lessons=lessons,teacher_trace=teacher_trace,trained_root=trained,results=results,root_restored=True)
    finally:require(cp.restore()==root,'exact final same owner root restore')
    return dict(status='complete',train_only_gate=gate,arms=out,no_held_fit=True,root_restored=True)

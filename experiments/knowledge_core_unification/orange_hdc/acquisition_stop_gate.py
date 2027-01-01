"""Actual current TRAIN source gate only; held observations are refused as inputs."""
from native_dht_window import require

def train_gate(rows,train,facts):
    require(type(rows)is dict and type(train)is tuple and train and tuple(rows)==train and len(set(train))==len(train)
            and type(facts)is dict and tuple(facts)==train,
            'exact declared TRAIN-only ordered scope and current fact witnesses')
    for s,v in rows.items():
        require(type(s)is str and s.startswith('train-'),'no held or unknown source in acquisition decision')
        f=facts[s];p=v['preparation'][0]
        if not (f.get('current') is True and list(p.get('actual_source_ids',()))==f.get('source_bpe')
                and v['correct'] and v['finish']=='learned_eos' and p['bound']
                and len(v['rows'])==len(v['expected_ids'])
                and all(r['eventful']and r.get('target')==r['winner']and r.get('target_margin',0)>0 for r in v['rows'])):
            return False
    return True

def current_facts(core,bridge,train):
    require(bridge.core is core and bridge.active is None,'quiescent actual TRAIN fact scope')
    out={}
    for s in train:
        require(s.startswith('train-'),'no held source fact query')
        q=bridge.declared[s];cue,ctx=bridge.query[s]
        status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
        try:
            current=bool(f is not None and status=='QUALIFIED' and bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation))
            out[s]=dict(current=current,status=status,source_bpe=list(core.encode_text(q.prompt)),revision=cue.revision,
                        evidence_digest=None if not current else f.evidence_digest,epoch=None if not current else f.fact_epoch)
        finally:
            if f is not None:bridge.fact_registry.release(f)
    return out

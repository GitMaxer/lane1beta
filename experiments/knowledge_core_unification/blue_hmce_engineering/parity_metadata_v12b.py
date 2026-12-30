"""Only native Flat language_memory_records[i].observed_at is wall-clock metadata.
No live object modification and no broad timestamp key exclusion.
"""
from datetime import datetime,timezone
from typed_geometry import require

def training_parity_fingerprint(snapshot,pair_ids,digest):
    require(type(snapshot)is dict and type(snapshot.get('core'))is dict,'exact runtime export')
    core=snapshot['core'];records=core.get('language_memory_records')
    require(type(records)is list and len(records)==len(pair_ids) and len(set(pair_ids))==len(pair_ids),'exact pristine probe observed training record inventory')
    require([r.get('pair_id')for r in records]==list(pair_ids),'exact actual ordered provenance pair IDs')
    records_copy=[];timestamps=[]
    for i,r in enumerate(records):
        require(type(r)is dict and type(r.get('observed_at'))is str and r.get('split')=='train'and r.get('training_status')in ('observed','partially_trained','fully_trained'),'native language memory ledger')
        t=datetime.fromisoformat(r['observed_at'])
        require(t.tzinfo is not None and t.utcoffset()==timezone.utc.utcoffset(t),'exact native UTC wall-clock provenance timestamp')
        q=dict(r);q['observed_at']='<native UTC observation timestamp normalized for paired training parity only>'
        records_copy.append(q);timestamps.append(dict(path=['core','language_memory_records',i,'observed_at'],pair_id=r['pair_id'],value=r['observed_at']))
    normalized=dict(snapshot);normalized['core']=dict(core);normalized['core']['language_memory_records']=records_copy
    return dict(raw_owner=digest(snapshot),normalized_owner=digest(normalized),raw_rng=digest(snapshot['rng']),
                raw_organism_rng=digest(snapshot['organism_python_rng']),timestamps=timestamps,
                normalized_provenance=digest(records_copy))

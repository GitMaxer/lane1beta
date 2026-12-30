"""Independent actual source/rank/physical fork audit; no speech inference."""
import hashlib,json,sys
from pathlib import Path
import panel as rp
from native_flat_scope import require
from shared_pins import PINNED
from verify_native_source_history import expected_fact
from verify_native_map import inspect_query
from bpe_input import BPECodec
from source_bound_sbc import transform
MODES=('stock','cue_control','cue_token_stock','cue_token_raw','cue_token_bound')
def sha(x):return hashlib.sha256(x).hexdigest()
def run(path,assets,position_extension=False,strict_extension=False,predecision_extension=False):
    modes=MODES+(("cue_token_position_shadow","cue_token_position") if position_extension else ())+(("cue_token_strict",)if strict_extension else ())+(("cue_token_predecision",)if predecision_extension else ());raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['source_pins']==PINNED and not x.get('failure')and tuple(x['arms'])==modes,'complete actual current source DHT rank fork')
    p={q.source_id:q for q in rp.source_panel()};facts=rp.observed_facts();codec=BPECodec(assets);source={}
    for lesson in x['lessons']:
        sid=lesson['sid'];q=p[sid];ids=list(codec.tokens(q.raw)[0]);prep=lesson['preparation'][0];require(prep['actual_source_ids']==ids and len(lesson['actual_source_write_witnesses'])==1,'actual source BPE matched store')
        w=lesson['actual_source_write_witnesses'][0];f=w['source'];eid=w['episode_id'];require(w['status']=='witnessed_historical_write'and w['owner_address_verified']and not w['retention_permission']and w['before_next']==eid and w['after_next']==eid+1 and eid not in source,'exact historical actual source address')
        require(f['raw_sha']==sha(q.raw)and f['source_bpe']==ids and f['source_id']==sid and f['revision']==q.revision and f['selected_sha']in prep['selected_sha']and f['fact_evidence']==expected_fact(q,facts)and f['fact_epoch']==len(facts),'independent historical source proof')
        source[eid]=dict(sid=sid,key=q.key+(q.context.literal,q.operation),bpe=ids)
    require(len(source)==24 and len(x['panel'])==6,'exact actual source roster')
    arms={};first={}
    for name,a in x['arms'].items():
        require(a['root_restored']and tuple(a['evaluations'])==tuple(x['panel']),'matched actual read panel')
        for z in a['evaluations'].values():inspect_query(z)
        require(a['correct']==sum(z['correct']for z in a['evaluations'].values()),'strict actual free content and EOS')
        rows=[]
        for r in a['actual_retrieval']:
            sid=r['source'];q=p[sid];key=q.key+(q.context.literal,q.operation);ids=[e for e,v in source.items()if v['sid']==sid];slots=[e for e,v in source.items()if v['key']==key]
            require(set(r['native'])<=set(source)and set(r['returned'])<=set(source),'actual native current roster ranking')
            require(r.get('exact_source_ids',ids)==ids and r.get('slot_ids',slots)==slots,'same observed source slot join')
            if r['research_override']:
                z=r['source_proof'];require(name in ('cue_token_raw','cue_token_bound','cue_token_position_shadow','cue_token_position','cue_token_strict','cue_token_predecision')and r['qualified']and z['source_id']==sid and z['raw_sha']==sha(q.raw)and z['source_bpe']==list(codec.tokens(q.raw)[0])and z['fact_evidence']==expected_fact(q,facts),'actual source-current independent fact/raw before experimental rank')
                code=tuple(tuple(c)for c in r['query'])
                if name not in ('cue_token_raw','cue_token_strict'):code=transform(code,key,len(code[0]),64,13101,True)
                first.setdefault(name,{})
                if sid not in first[name]:first[name][sid]=code
            else:require(r['returned']==r['native'],'unqualified source unchanged original rank')
            rows.append(dict(source=sid,tick=r['tick'],qualified=r['qualified'],override=r['research_override'],source_exists=bool(ids),slot_exists=bool(slots),native_source=bool(set(r['native'])&set(ids)),returned_source=bool(set(r['returned'])&set(ids)),native_slot=bool(set(r['native'])&set(slots)),returned_slot=bool(set(r['returned'])&set(slots))))
        arms[name]=dict(correct=a['correct'],physical_query_ticks=sum(z['ticks']for z in a['evaluations'].values()),preconditions=a['preconditions'],actual_queries=len(rows),overrides=sum(r['override']for r in rows),source_queries=sum(r['source_exists']for r in rows),slot_queries=sum(r['slot_exists']for r in rows),native_source_hits=sum(r['native_source']for r in rows),returned_source_hits=sum(r['returned_source']for r in rows),native_slot_hits=sum(r['native_slot']for r in rows),returned_slot_hits=sum(r['returned_slot']for r in rows),rows=rows)
    negative=x['negative_retrieval'];require(not any(r['research_override']for r in negative),'unknown/conflicting source must not enter rank override')
    for z in x['negative'].values():inspect_query(z)
    a=first.get('cue_token_raw',{});b=first.get('cue_token_bound',{});both=set(a)&set(b)
    return dict(status='complete',seed=x['seed'],source_sha=sha(raw),historical_writes=len(source),arms=arms,negative_queries=len(negative),negative_overrides=0,negative_correct=sum(z['correct']for z in x['negative'].values()),raw_bound_common_first_queries=len(both),raw_bound_equal_first_queries=sum(a[s]==b[s]for s in both),root_restored=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))

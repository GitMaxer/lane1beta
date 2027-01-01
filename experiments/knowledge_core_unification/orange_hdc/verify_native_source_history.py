"""Independent archived cross-receipt verification; no live source authority."""
import hashlib,json,re,sys
from pathlib import Path
import panel as rp
from bpe_input import BPECodec
from shared_pins import PINNED
from native_flat_scope import require
from verify_live_dht import verify
def sha(x):return hashlib.sha256(x).hexdigest()
def valid_sha(x):return type(x)is str and re.fullmatch('[a-f0-9]{64}',x)is not None

def expected_fact(q,facts):
    f=[x for x in facts if x.context.literal==q.context.literal and getattr(x,q.cue.role).literal==q.cue.literal]
    partner='receiver'if q.cue.role=='giver'else'giver'
    require(len({getattr(x,partner).literal for x in f})==1 and len({x.group for x in f})>=2 and len({x.raw for x in f})>=2,'independently declared functional source evidence')
    proof=tuple(sorted((x.source_id,x.group,x.source_id,0,sha(x.raw),'positive')for x in f))
    return sha(repr(proof).encode())

def run(path,asset_dir):
    base=verify(path);raw=path.read_bytes();x=json.loads(raw);p={q.source_id:q for q in rp.source_panel()};facts=rp.observed_facts();codec=BPECodec(asset_dir)
    require(x['source_pins']==PINNED and x['root_restored'],'exact terminal source/run pins')
    table={};unqualified=[]
    for lesson in x['lessons']:
        sid=lesson['sid'];q=p[sid];ids=list(codec.tokens(q.raw)[0]);prep=lesson['preparation']
        require(len(prep)==1 and prep[0]['actual_source_ids']==ids and len(lesson['writes'])==1 and lesson['writes'][0]['source_bpe']==ids,'actual observed source BPE/preparation')
        native=lesson['native_status'];credit=native['token_credit_receipts'];trace=lesson['writes'][0]['actual_teacher_trace']
        require(len(credit)==len(trace)and [a['target_token_id']for a in credit]==trace and [a['target_position']for a in credit]==list(range(len(trace)))and all(a['prefix_ids']==trace[:i]for i,a in enumerate(credit))and trace[-1]==rp.EOS,'actual native teacher transcript/terminal position')
        require(len(lesson['actual_source_write_witnesses'])==lesson['actual_store_attempts'],'actual store/receipt accounting')
        for w in lesson['actual_source_write_witnesses']:
            require(w['source_id']==sid and w['retention_permission']is False,'historical source never grants retention permission')
            if w.get('status')!='witnessed_historical_write':
                unqualified.append(dict(source=sid,status=w.get('status'),reason=w.get('reason')));continue
            r=w['source'];eid=w['episode_id'];require(type(eid)is int and eid not in table and eid==w['before_next']and w['after_next']==eid+1 and w['accepted']and w['owner_address_verified'],'fresh actual native source owner address')
            require(r['source_id']==sid and r['revision']==q.revision and r['raw_sha']==sha(q.raw)and r['source_bpe']==ids and prep[0]['bound']and r['selected_sha']in prep[0]['selected_sha'],'source raw/BPE/current selection cross receipt')
            require(r['fact_evidence']==expected_fact(q,facts) and r['fact_epoch']==len(facts),'independent fact proof digest and epoch')
            keys=('payload_sha','physical_row_sha','context_sha','language_receipt_sha','original_slots_sha','bound_slots_sha')
            require(all(valid_sha(w[z])for z in keys) and valid_sha(r['selected_sha']),'archived owner/row/context receipt syntactic SHA')
            table[eid]=dict(source=sid,bpe=ids,raw_sha=r['raw_sha'],selected_sha=r['selected_sha'],fact_evidence=r['fact_evidence'],fact_epoch=r['fact_epoch'],key=q.key,context=q.context.literal,operation=q.operation,owner_address_verified=True,retention_permission=False)
    audit=x['stored_address_audit'];residents={r['ep_id']for r in audit['rows']}
    require(len(residents)==audit['resident_count'] and residents==set(table),'all current resident rows must have exact historical witness for this audit')
    require(len(table)==base['actual_stores'] and not unqualified,'every actual stored row has independently joined historical source')
    row_checks=0
    for row in x['live_query_shadow']['rows']:
        q=p[row['source']];ids=list(codec.tokens(q.raw)[0])
        source=sorted(i for i,v in table.items()if v['bpe']==ids)
        slot=sorted(i for i,v in table.items()if(v['key'],v['context'],v['operation'])==(q.key,q.context.literal,q.operation))
        require(source==row['exact_source_ids'] and slot==row['declared_slot_ids']and row['resident_count']==len(table)and set(row['native'])<=residents and set(row['exact'])<=residents,'independent live exact-source/declared slot candidate join')
        row_checks+=1
    return dict(status='complete',seed=x['seed'],source_sha=sha(raw),verified_historical_writes=len(table),source_table=table,verified_live_source_slot_queries=row_checks,raw_payload_hashes_not_independently_recomputed=True,current_retention_authority=False,base=base)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))

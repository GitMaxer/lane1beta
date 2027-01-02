"""Small transparent source/physical receipt excerpt, not full vector archives."""
import json
from pathlib import Path
p=Path(__file__).parent
def read(n):return json.loads((p/n).read_text())
out={}
fresh=read('receipt.json')['rows']
# Explicit synthetic leading-space fixture, one seed, all arms.
out['fresh_literal_example']=[dict(seed=r['seed'],arm=r['arm'],side=r['side'],source_hex=r['receipt']['source_hex'],native_ids=r['receipt']['stock_ids'],literal_ids=r['receipt']['ids'],resolved_sha=r['query']['sha'],physical=[{k:f['sha'][k] for k in ('input','ec','dg','ca3','context')} for f in r['frames']]) for r in fresh if r['seed']==103 and r['pair']==0 and not r['plain']]
runs=read('trainer_receipt.json')['runs']
out['writer_example']=[dict(seed=r['seed'],arm=r['arm'],rows=[dict(source_hex=x['source']['source_hex'],stimulus_ids=x['stimulus_ids'],targets=x['targets'],query_sha=x['query']['resolved_sha'],writer={k:x['stores'][0].get(k) for k in ('tick','key_sha','accepted','eid','stored_hashes','native_address_verified')},terminal_credit={k:x['stores'][0]['receipt'].get(k) for k in ('target_position','target_token_id','event_position','window_offset')},certified=x['certified']) for x in r['rows'][:2]]) for r in runs if r['seed']==107]
# Actual alternate segment source recovery for original long-context collision.
base=read('scale_receipt.json')['rows'];recovery=read('recovery_receipt.json')['rows']
idx={(r['seed'],r['pair'],r['side'],r['arm']):r for r in base if r['length']==64}
pair=next((s,i) for s in (111,112) for i in range(4) if idx[s,i,0,'layout']['frames'][0]['sha']['dg']==idx[s,i,1,'layout']['frames'][0]['sha']['dg'])
out['physical_recovery_example']=[dict(seed=r['seed'],pair=r['pair'],side=r['side'],arm=r['arm'],source_sha=r['source_sha'],query_sha=r['query_sha'],physical=[{k:f['sha'][k] for k in ('input','ec','dg','ca3','context')} for f in r['frames']]) for r in recovery if (r['seed'],r['pair'])==pair]
(p/'evidence_excerpt.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('excerpt entries',len(out['fresh_literal_example']),len(out['writer_example']),len(out['physical_recovery_example']))

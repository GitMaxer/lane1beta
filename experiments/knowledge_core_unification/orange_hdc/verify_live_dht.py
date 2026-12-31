"""Independent actual resident/query consistency summary, no answer inference."""
import argparse,json,hashlib
from pathlib import Path
from native_flat_scope import require
from shared_pins import PINNED
from verify_native_map import inspect_query

def verify(path):
 raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['source_pins']==PINNED and not x.get('failure'),'complete native physical DHT run')
 require(tuple(l['sid']for l in x['lessons'])==tuple(x['train']),'frozen physical teacher order')
 stores=sum(l['actual_stores']for l in x['lessons']);attempts=sum(l['actual_store_attempts']for l in x['lessons']);require(stores<=attempts,'actual store accounting')
 for r in x['actual_free_eval'].values():inspect_query(r)
 rows=x['live_query_shadow']['rows'];require(len(rows)<=128,'bounded actual shadow');source=[r for r in rows if r['exact_source_ids']];slot=[r for r in rows if r['declared_slot_ids']]
 for r in rows:
  require(len(r['source_sha'])==len(r['receipt'])==64 and type(r['tick'])is int and r['resident_count']>0 and len(r['query'])==4 and all(len(c)==16 for c in r['query']),'actual recall code/window receipt')
  require(r['native_source_hit']==bool(set(r['native'])&set(r['exact_source_ids']))and r['exact_source_hit']==bool(set(r['exact'])&set(r['exact_source_ids']))and r['native_slot_hit']==bool(set(r['native'])&set(r['declared_slot_ids']))and r['exact_slot_hit']==bool(set(r['exact'])&set(r['declared_slot_ids']))and r['top_overlap']==len(set(r['native'])&set(r['exact'])),'actual candidate overlap accounting')
 audit=x['stored_address_audit'];require(audit['owner_restored'],'read-only resident audit owner')
 return dict(seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),actual_stores=stores,store_attempts=attempts,actual_live_queries=len(rows),empty_queries=x['live_query_shadow']['empty_queries'],exact_source_queries=len(source),native_exact_source_hits=sum(r['native_source_hit']for r in source),shadow_exact_source_hits=sum(r['exact_source_hit']for r in source),declared_slot_queries=len(slot),native_slot_hits=sum(r['native_slot_hit']for r in slot),shadow_slot_hits=sum(r['exact_slot_hit']for r in slot),top_overlap=sum(r['top_overlap']for r in rows),stored_address_audit={k:v for k,v in audit.items()if k!='rows'},root_restored=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(verify(a.source),indent=2)+'\n')

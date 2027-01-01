import json,sys,hashlib,time
from pathlib import Path
import panel as rp
from native_flat_scope import require
from qualified_slot_window import SourceRow,QueryPermit
from strict_qualified_slot_window import StrictSlotWindow
from source_bound_sbc import rank
from verify_native_source_history import expected_fact
def run(path):
 raw=path.read_bytes();x=json.loads(raw);h=x['current_history_lifecycle'];require(h['status']=='complete'and h['address_geometry']['status']=='complete'and h['owner_exact'],'qualified historical actual rows')
 g=h['address_geometry'];witness={w['episode_id']:w for l in x['lessons']for w in l['actual_source_write_witnesses']};panel={q.source_id:q for q in rp.source_panel()};facts=rp.observed_facts()
 rows=tuple(SourceRow(r['episode_id'],tuple(r['key']),tuple(tuple(c)for c in r['codes']),float(r['salience']),r['source'],witness[r['episode_id']]['source']['revision'],witness[r['episode_id']]['source']['raw_sha'],witness[r['episode_id']]['source']['fact_evidence'],witness[r['episode_id']]['original_slots_sha'])for r in g['rows'])
 owner=object();source_pin=hashlib.sha256(raw).hexdigest();w=StrictSlotWindow.build(owner,rows,source_pin);out=[]
 for arm in h['phase_probe']['arms'].values():
  for r in arm['live_query_shadow']['rows']:
   q=panel[r['source']];k=q.key+(q.context.literal,q.operation);proof=expected_fact(q,facts);p=QueryPermit(owner,object(),k,q.source_id,q.revision,hashlib.sha256(q.raw).hexdigest(),proof);codes=tuple(tuple(c)for c in r['query'])
   expected=rank(codes,[dict(episode_id=z.episode_id,codes=z.codes,salience=z.salience)for z in rows if z.key==k],16,64)
   y=w.query(owner,p,lambda:p,lambda:source_pin,lambda x:x,codes);require(y['hits']==expected and not y['stale']and not y['fact_mismatch'],'actual archive same independently declared fact proof')
   out.append(dict(source=q.source_id,eligible=y['eligible'],hits=y['hits'],fact_sha=proof,actual_source_fixture_current=True))
 return dict(status='complete',source_sha=source_pin,rows=out,no_authority=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2))

import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import panel as rp
from qualified_slot_window import QualifiedSlotWindow,QueryPermit,SourceRow
from source_bound_sbc import rank
def test(rows,queries,kind,seed):
 owner=object();h=hashlib.sha256(repr([(r.episode_id,r.key,r.row_sha)for r in rows]).encode()).hexdigest();t=time.perf_counter();w=QualifiedSlotWindow(owner,rows,h);build=time.perf_counter()-t
 metrics=dict(kind=kind,seed=seed,rows=len(rows),queries=len(queries),build_s=build,full_filter_s=0.,directory_s=0.,qualifier_calls=0,exact=0,eligible=0)
 for codes,key in queries:
  p=QueryPermit(owner,object(),key,'query',0,h,h)
  t=time.perf_counter();ref=rank(codes,[dict(episode_id=r.episode_id,codes=r.codes,salience=r.salience)for r in rows if r.key==key],16,64);metrics['full_filter_s']+=time.perf_counter()-t
  def current(r):metrics['qualifier_calls']+=1;return r
  t=time.perf_counter();got=w.query(owner,p,lambda:p,lambda:h,current,codes);metrics['directory_s']+=time.perf_counter()-t
  assert got['hits']==ref;metrics['exact']+=1;metrics['eligible']+=len(got['eligible'])
 return metrics
if __name__=='__main__':
 path=Path(sys.argv[1]);src=Path(sys.argv[2]);x=json.loads(src.read_bytes());h=x['current_history_lifecycle'];g=h['address_geometry'];proof={w['episode_id']:w for l in x['lessons']for w in l['actual_source_write_witnesses']};p={q.source_id:q for q in rp.source_panel()}
 rows=tuple(SourceRow(r['episode_id'],tuple(r['key']),tuple(tuple(c)for c in r['codes']),float(r['salience']),r['source'],proof[r['episode_id']]['source']['revision'],proof[r['episode_id']]['source']['raw_sha'],proof[r['episode_id']]['source']['fact_evidence'],proof[r['episode_id']]['original_slots_sha'])for r in g['rows'])
 queries=[]
 for a in h['phase_probe']['arms'].values():
  for r in a['live_query_shadow']['rows']:
   q=p[r['source']];queries.append((tuple(tuple(c)for c in r['query']),q.key+(q.context.literal,q.operation)))
 d=dict(status='in_progress',rows=[test(rows,queries,'actual_archive_fixture_current',9123)]);path.write_text(json.dumps(d,indent=2))
 for seed in(14801,14803):
  r=np.random.default_rng(seed)
  for n in(128,512,4096,9600):
   rec=[];dummy='a'*64
   for i in range(n):
    k=('scope','giver','person',str(i//4),'north','partner');codes=tuple(tuple(map(int,c))for c in r.integers(0,64,(4,16)));rec.append(SourceRow(i,k,codes,float(r.random()),str(i),0,dummy,dummy,dummy))
   q=[(rec[int(i)].codes,rec[int(i)].key)for i in r.choice(n,16,replace=False)]
   d['rows'].append(test(tuple(rec),q,'synthetic',seed));path.write_text(json.dumps(d,indent=2))
 d['status']='complete';path.write_text(json.dumps(d,indent=2))

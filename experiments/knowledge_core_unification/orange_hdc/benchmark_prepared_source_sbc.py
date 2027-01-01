import json,sys,time,statistics
from pathlib import Path
import numpy as np
import panel as rp
from source_bound_sbc import transform,rank
from prepared_source_sbc import PreparedSourceSBC,source_pin
def run(rows,queries,kind,seed):
 n=16;bl=64;pin=source_pin(rows);t=time.perf_counter();p=PreparedSourceSBC.build(rows,pin,n,bl);build_s=time.perf_counter()-t
 t=time.perf_counter();enc=[{**r,'codes':transform(r['codes'],r['key'],n,bl,13101)}for r in rows];encode_s=time.perf_counter()-t
 # Exact source slot metadata independent, lookup-only baseline.
 t=time.perf_counter();directory={}
 for r in rows:directory.setdefault(r['key'],[]).append(r['episode_id'])
 metadata_build=time.perf_counter()-t
 times={m:0. for m in('scalar','packed','bitmap','bitmap_strict','metadata')};work=[];checks=0
 for codes,key in queries:
  t=time.perf_counter();q=transform(codes,key,n,bl,13101);ref=rank(q,enc,n,bl);times['scalar']+=time.perf_counter()-t
  for mode in ('packed','bitmap','bitmap_strict'):
   t=time.perf_counter();z,w,f=p.query(codes,key,pin,p.history.snapshot_sha256,mode);times[mode]+=time.perf_counter()-t
   assert [(i,s)for i,s,_ in z]==ref;checks+=1
   if mode=='bitmap':work.append(dict(candidates=w,fallback=f))
  t=time.perf_counter();_ = directory.get(key,());times['metadata']+=time.perf_counter()-t
 return dict(kind=kind,seed=seed,rows=len(rows),queries=len(queries),exact_rank_checks=checks,build_s=build_s,raw_transform_build_s=encode_s,metadata_build_s=metadata_build,times=times,bitmap_index_bytes=p.bitmap.index_bytes,packed_index_logical=p.history.index_estimate_bytes,bitmap_candidate_work=work,source_sha=pin)
if __name__=='__main__':
 dest=Path(sys.argv[1]);src=Path(sys.argv[2]);x=json.loads(src.read_bytes());h=x['current_history_lifecycle'];require_actual=h['address_geometry']['status']=='complete';assert require_actual
 raw=h['address_geometry']['rows'];rows=tuple({**r,'key':tuple(r['key']),'codes':tuple(tuple(c)for c in r['codes'])}for r in raw)
 panel={q.source_id:q for q in rp.source_panel()};queries=[]
 for a in h['phase_probe']['arms'].values():
  for r in a['live_query_shadow']['rows']:
   q=panel[r['source']];queries.append((tuple(tuple(c)for c in r['query']),q.key+(q.context.literal,q.operation)))
 d=dict(status='in_progress',rows=[run(rows,queries,'actual_archived_live_source',9123)]);dest.write_text(json.dumps(d,indent=2))
 for seed in(13801,13803):
  r=np.random.default_rng(seed)
  for n in(128,512,4096,9600):
   rec=[];inactive=(round(.5*63)+3*np.arange(16))%64
   for i in range(n):
    z=r.integers(0,64,(4,16));z[1]=inactive;active=r.choice(16,2,replace=False);z[1,active]=(inactive[active]+1)%64;z[2,:12]=r.choice([0,8,16])
    rec.append(dict(episode_id=i,codes=tuple(tuple(map(int,c))for c in z),key=('scope','giver','person',str(i%max(8,n//4)),'north','partner'),salience=float(r.random())))
   q=[(rec[int(i)]['codes'],rec[int(i)]['key'])for i in r.choice(n,16,replace=False)]
   d['rows'].append(run(tuple(rec),q,'synthetic_correlated_fixture',seed));dest.write_text(json.dumps(d,indent=2))
 d['status']='complete';dest.write_text(json.dumps(d,indent=2))

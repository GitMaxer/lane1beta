import argparse,json,time
from pathlib import Path
import torch
from probe import core,PIN,ASSETS
from occurrence import analyze
from optimized import matched_only
from compiled import CompiledOccurrenceIndex
from fixtures import CASES
from perf import bench
def run(a):
 torch.set_num_threads(1);c=core(a,97,'forward');b=c.role_filler_binder;original=dict(b.dynamic_stdp_role_map);rows=[]
 items=[(t,c.encode_text(t)) for _,t in CASES]
 for size in (len(original),1000,10000):
  b.dynamic_stdp_role_map=dict(original)
  for i in range(size-len(original)):b.dynamic_stdp_role_map[f'absentlexicalitem{i:06d}']='synthetic_type'
  start=time.perf_counter();index=CompiledOccurrenceIndex(b);build=1000*(time.perf_counter()-start)
  def cached():return [index.analyze(b,t,ids,c._id_to_token_raw) for t,ids in items]
  def opt():return [matched_only(b,t,ids,c._id_to_token_raw) for t,ids in items]
  def native():return [b.extract_slot_bindings(t) for t,_ in items]
  assert cached()==opt()
  # Verify changed map rejects rather than using a stale type alias.
  b.dynamic_stdp_role_map['doctor']='changed_type'
  try:
   index.analyze(b,items[0][0],items[0][1],c._id_to_token_raw)
   raise AssertionError('stale map accepted')
  except ValueError:pass
  finally:b.dynamic_stdp_role_map['doctor']='person'
  row=dict(size=size,prompts=len(items),native=bench(native),compiled=bench(cached),build_ms=build,receipts_equal=len(items))
  rows.append(row);print(row,flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,asset_sha256=ASSETS,rows=rows),f,indent=2);f.write('\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())

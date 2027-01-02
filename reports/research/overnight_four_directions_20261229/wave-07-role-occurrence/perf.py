import argparse,json,statistics,time
from pathlib import Path
import torch
from probe import core,PIN,ASSETS
from occurrence import analyze
from optimized import matched_only
from fixtures import CASES
def bench(fn):
 durations=[]
 for _ in range(3):
  start=time.perf_counter();fn();durations.append(1000*(time.perf_counter()-start))
 return dict(samples_ms=durations,median_ms=statistics.median(durations))
def run(a):
 torch.set_num_threads(1);c=core(a,97,'forward');b=c.role_filler_binder;original=dict(b.dynamic_stdp_role_map);rows=[]
 items=[(t,c.encode_text(t)) for _,t in CASES]
 for size in (len(original),1000,10000):
  b.dynamic_stdp_role_map=dict(original)
  for i in range(size-len(original)):b.dynamic_stdp_role_map[f'absentlexicalitem{i:06d}']='synthetic_type'
  def ref():return [analyze(b,t,ids,c._id_to_token_raw) for t,ids in items]
  def opt():return [matched_only(b,t,ids,c._id_to_token_raw) for t,ids in items]
  def native():return [b.extract_slot_bindings(t) for t,_ in items]
  assert ref()==opt()
  row=dict(size=size,prompts=len(items),native=bench(native),reference=bench(ref),matched_only=bench(opt),receipts_equal=len(items))
  rows.append(row);print(row,flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,asset_sha256=ASSETS,rows=rows),f,indent=2);f.write('\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())

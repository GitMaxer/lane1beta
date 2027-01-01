"""Synthetic identity memory and lookup comparison: Bank vs immutable V2 compact."""
import argparse,gc,importlib.util,json,sys,time,tracemalloc
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y176"))
spec=importlib.util.spec_from_file_location("y186_stress",ROOT/"y186"/"stress.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from qualified_read import Bank,CompactBank,freeze
from qualified_read.bank import export_records
def run(n,V):
 o=object();rev="4"*64;ep=(1,);bank=Bank(o,rev,ep,(mod.row(i,V,"packed")for i in range(n)))
 expected=[r.binding for r in export_records(bank,o,rev,ep)];data,h=freeze(bank,o,rev,ep,version=2)
 o2=object();gc.collect();t=time.perf_counter_ns();C=CompactBank(data,h,o2,rev,ep,expected);open_ms=(time.perf_counter_ns()-t)/1e6
 C.close();del C;gc.collect();tracemalloc.start();gc.collect();base=tracemalloc.get_traced_memory()[0];C=CompactBank(data,h,o2,rev,ep,expected);gc.collect();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
 retained_meta=cur-base;peak_meta=peak-base
 rng=np.random.default_rng(20261230+n);indices=rng.integers(0,n,min(4096,4*n))
 times={"record":[],"compact":[]}
 for i in range(5):
  for mode in ("record","compact")if i%2==0 else("compact","record"):
   B,ow=(bank,o)if mode=="record"else(C,o2);t=time.perf_counter_ns()
   for idx in indices:assert B.lookup(ow,rev,ep,expected[idx])is not None
   times[mode].append((time.perf_counter_ns()-t)/1e6)
 for i in np.unique(indices):
  b=expected[i];a,e,x=bank.lookup(o,rev,ep,b);aa,ee,xx=C.lookup(o2,rev,ep,b)
  assert a.tobytes()==aa.tobytes() and e==ee and x==xx
 r=dict(rows=n,blob_bytes=len(data),compact_index_and_object_retained_bytes=retained_meta,compact_retained_including_blob=len(data)+retained_meta,temporary_open_peak_including_blob=len(data)+peak_meta,byte_storage=C.byte_storage,open_ms=open_ms,lookup_count=len(indices),unique_sampled=len(np.unique(indices)),median_lookup_ms={k:float(np.median(v))for k,v in times.items()},timings=times,synthetic_identity_scale=True,execution_permitted=False)
 C.close();bank.close();return r
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();V=mod.load();R=[]
 for n in(2048,16384,32768):
  r=run(n,V);print(r,flush=True);R.append(r)
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()

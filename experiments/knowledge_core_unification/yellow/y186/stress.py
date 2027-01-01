"""Synthetic identity scale using actual correction-value distribution only."""
import argparse,gc,hashlib,json,sys,time,tracemalloc
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y176"),str(ROOT/"y135"),str(ROOT/"y128")]
from qualified_read import Binding,Bank,Record,build_record,pack,freeze,restore
from qualified_read.bank import seal,export_records
from selected_archive import selected
from diagnose_split import dec
def sha(x):return hashlib.sha256(x).hexdigest()
def load():
 values=[]
 for seed in(3803,3809):
  root=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(root)+".native.parts.json");rec=Path(str(root)+".archive.json");v=json.loads((ROOT/"y161"/f"{seed}.json").read_text())
  assert json.loads(rec.read_text())["raw_sha256"]==v["raw_sha256"]
  choose={d["source"]:d["selected"]for d in v["source_records"]}
  for d in selected(man,rec,lambda r:r["stage"]=="inverse_calibration"):values.append((dec(d["delta"]),choose[d["source"]]))
 assert len(values)==72
 return values
def row(i,V,mode):
 x,c=V[i%len(V)];b=Binding(i,f"synthetic-scale-{i}",sha(f"synthetic-feature:{i}".encode()),sha(f"synthetic-fact:{i}".encode()))
 if mode=="packed":return build_record(b,x,c)
 p=pack(b,x,"fp32");h=sha(x.tobytes());return Record(b,p,None,h,True,seal(b,p.digest,h,True))
def run(n,V,mode):
 o=object();rev="4"*64;ep=(1,)
 def build():return Bank(o,rev,ep,(row(i,V,mode)for i in range(n)))
 gc.collect();t=time.perf_counter_ns();bank=build();build_ms=(time.perf_counter_ns()-t)/1e6
 del bank;gc.collect();tracemalloc.start();gc.collect();base=tracemalloc.get_traced_memory()[0];bank=build();gc.collect();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
 record_bytes=cur-base;peak_bytes=peak-base
 expected=[r.binding for r in export_records(bank,o,rev,ep)]
 t=time.perf_counter_ns();data,h=freeze(bank,o,rev,ep,version=2);freeze_ms=(time.perf_counter_ns()-t)/1e6
 o2=object();t=time.perf_counter_ns();restored=restore(data,h,o2,rev,ep,expected);restore_ms=(time.perf_counter_ns()-t)/1e6
 assert restored.payload_bytes==bank.payload_bytes
 rng=np.random.default_rng(20261230+n);indices=rng.integers(0,n,min(4096,4*n))
 t=time.perf_counter_ns()
 for i in indices:
  v=restored.lookup(o2,rev,ep,expected[i]);assert v is not None
 rt=(time.perf_counter_ns()-t)/1e6
 for i in np.unique(indices):
  b=expected[i];a,e,x=bank.lookup(o,rev,ep,b);aa,ee,xx=restored.lookup(o2,rev,ep,b)
  assert a.tobytes()==aa.tobytes()and e==ee and x==xx
 result=dict(rows=n,mode=mode,retained_python_bytes=record_bytes,construct_peak_python_bytes=peak_bytes,packed_payload_bytes=bank.payload_bytes,snapshot_bytes=len(data),build_ms=build_ms,freeze_ms=freeze_ms,restore_ms=restore_ms,timed_lookup_count=len(indices),lookup_total_ms=rt,sampled_unique=len(np.unique(indices)),synthetic_identity_scale=True,execution_permitted=False)
 bank.close();restored.close()
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();V=load();R=[]
 for n in(256,2048,16384):
  for m in("fp32","packed"):
   r=run(n,V,m);R.append(r);print(r,flush=True)
 # No allocation of a deliberately beyond-limit full-FP32 bank; exact
 # capacity arithmetic and a real bounded small guard test below.
 n=32768;r=run(n,V,"packed");R.append(r);print(r,flush=True)
 assert 32768*(2064+8)>64*1024**2
 try:Bank(object(),"4"*64,(1,),[row(0,V,"fp32")],max_bytes=2064);raise AssertionError("payload cap not enforced")
 except ValueError:pass
 with a.out.open("x")as f:json.dump(dict(results=R,fp32_max_capacity_rejected_by_exact_bound=True,execution_permitted=False),f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()

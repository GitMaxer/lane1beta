"""Paired materialized vs streaming verified compact open, synthetic identity scale."""
import argparse,gc,importlib.util,json,sys,time,tracemalloc,threading
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"y176"))
spec=importlib.util.spec_from_file_location("y186_stress",ROOT/"y186"/"stress.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from qualified_read import Bank,CompactBank,freeze,restore
from qualified_read.bank import export_records,task
from qualified_read.snapshot import HEADER,RECORD
class MaterializedCompact(CompactBank):
 """Exact previous Y187 constructor retained only for benchmark."""
 def __init__(self,data,h,owner,revision,epochs,expected):
  checked=restore(data,h,owner,revision,epochs,expected);self._payload=checked.payload_bytes;checked.close();del checked
  magic,count,ne,rev,size=HEADER.unpack_from(data);off=HEADER.size+8*ne;end=off+size
  rows=np.empty(count,np.uint32);offsets=np.empty(count,np.uint32)
  for i in range(count):
   rows[i]=RECORD.unpack_from(data,off)[0];offsets[i]=off
   row,ns,mid,exact,scale,error,npay=RECORD.unpack_from(data,off);off+=RECORD.size+ns+96+npay
  assert off==end
  self._rows=np.frombuffer(rows.tobytes(),np.uint32);self._offsets=np.frombuffer(offsets.tobytes(),np.uint32)
  self._data=data;self._sha=h;self._owner=owner;self._revision=revision;self._epochs=epochs;self._thread=threading.current_thread();self._task=task();self._closed=False
def run(n,V):
 o=object();rev="4"*64;ep=(1,);bank=Bank(o,rev,ep,(mod.row(i,V,"packed")for i in range(n)))
 expected=[r.binding for r in export_records(bank,o,rev,ep)];data,h=freeze(bank,o,rev,ep,version=2)
 bank.close();del bank;gc.collect()
 owner=object();modes={"materialized":MaterializedCompact,"streaming":CompactBank};times={k:[]for k in modes};peaks={};retained={}
 for mode,F in modes.items():
  gc.collect();tracemalloc.start();gc.collect();base=tracemalloc.get_traced_memory()[0];b=F(data,h,owner,rev,ep,expected);gc.collect();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
  peaks[mode]=len(data)+peak-base;retained[mode]=len(data)+cur-base
  b.close()
 for i in range(3):
  for mode in ("materialized","streaming")if i%2==0 else("streaming","materialized"):
   t=time.perf_counter_ns();b=modes[mode](data,h,owner,rev,ep,expected);times[mode].append((time.perf_counter_ns()-t)/1e6);b.close()
 A=MaterializedCompact(data,h,owner,rev,ep,expected);B=CompactBank(data,h,owner,rev,ep,expected);assert A.payload_bytes==B.payload_bytes and A.snapshot_bytes(owner,rev,ep)==B.snapshot_bytes(owner,rev,ep)
 rng=np.random.default_rng(20261230+n);indices=np.unique(rng.integers(0,n,min(4096,4*n)))
 for i in indices:
  p=expected[i];a,e,x=A.lookup(owner,rev,ep,p);b,f,y=B.lookup(owner,rev,ep,p);assert a.tobytes()==b.tobytes() and e==f and x==y
 A.close();B.close()
 return dict(rows=n,blob_bytes=len(data),peak_including_blob=peaks,retained_including_blob=retained,median_open_ms={k:float(np.median(v))for k,v in times.items()},timings=times,unique_samples=len(indices),synthetic_identity_scale=True,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();V=mod.load();R=[]
 for n in(2048,16384,32768):
  r=run(n,V);print(r,flush=True);R.append(r)
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()

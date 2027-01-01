import argparse,gc,json,sys,tracemalloc
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import dec
from selected_archive import selected
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding,pack
from packed_only import Bank,build_record,sha
def retained(factory):
 gc.collect();tracemalloc.start();gc.collect();base=tracemalloc.get_traced_memory()[0];obj=factory();gc.collect();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
 return obj,cur-base,peak-base
def run(seed):
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".inverse.json").read_text());v=json.loads((ROOT/"y161"/f"{seed}.json").read_text())
 assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS" and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]==v["raw_sha256"]
 chosen={x["source"]:x for x in v["source_records"]};rows=[]
 for d in selected(man,rec,lambda d:d["stage"]=="inverse_calibration"):
  q=chosen[d["source"]];assert q["row"]==d["row"]
  z=dec(d["delta"]);bind=Binding(d["row"],d["source"],d["post_feature_sha"],sha((d["source"]+":"+str(d["row"])).encode()))
  rows.append((bind,z,q["selected"]))
 assert len(rows)==len(chosen)==36
 owner=object();rev=v["final_weight_sha"];epochs=(1,)
 # Equivalent baseline entry holds actual original bytes, binding
 # and original SHA, no original ndarray reference.
 def raw():
  return {b.row:(b,x.tobytes(),sha(x.tobytes()))for b,x,m in rows}
 def packed():
  return Bank(owner,rev,epochs,(build_record(b,x,m)for b,x,m in rows))
 base,base_mem,base_peak=retained(raw);bank,packed_mem,packed_peak=retained(packed)
 r=[]
 for b,x,m in rows:
  entry=bank.lookup(owner,rev,epochs,b);d,e,exact=entry;ref=pack(b,x,m)
  zero=not np.count_nonzero(x)
  assert np.array_equal(d,ref.decode()) and (e==ref.error_bound or zero and e==0.)and exact==(sha(d.tobytes())==sha(x.tobytes()))
  assert bank.lookup(owner,rev,(2,),b)is None and base[b.row][1]==x.tobytes()
  r.append(dict(source=b.source,row=b.row,mode=m,zero=zero,exact=exact,decoded_sha=sha(d.tobytes()),actual_error_upper=e))
 result=dict(seed=seed,raw_sha256=v["raw_sha256"],records=r,raw_payload_bytes=sum(len(v[1])for v in base.values()),packed_payload_bytes=bank.payload_bytes,raw_retained_bytes=base_mem,packed_retained_bytes=packed_mem,raw_construct_peak_bytes=base_peak,packed_construct_peak_bytes=packed_peak,execution_permitted=False)
 bank.close();assert bank.payload_bytes==0
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print({k:v for k,v in r.items()if k!="records"},sum(v["zero"]for v in r["records"]),sum(v["exact"]for v in r["records"]))
if __name__=="__main__":main()

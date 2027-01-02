import argparse,json
from hashlib import sha256
from pathlib import Path
from dataclasses import replace
try:
    from .benchmark_prefix_selection import (SPLITS,CAPS,fixture,features,oracle,load_core,bind_hkb_read,caller_catalog_pin,CB,FULL,OWNER,S)
except ImportError:
    from benchmark_prefix_selection import (SPLITS,CAPS,fixture,features,oracle,load_core,bind_hkb_read,caller_catalog_pin,CB,FULL,OWNER,S)
from experiments.knowledge_core_unification.goa_yellow.linear_recursive import certified_linear_read
def run(h):
 b=bind_hkb_read(h.read);out={}
 for part,base in SPLITS.items():
  rs=[]
  for i in range(8):
   seed=base+i*7;w,q,laws=fixture(h,'narrow',seed,part=='held');f,fee=features(w,q,laws);expect=oracle(w,q,laws);z={}
   for cap in CAPS:
    z[str(cap)]={}
    for name,p in [('free',0),('rule',fee+1),('learn',fee+5)]:
     try:pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=min(CB.max_work_units,cap-p)))
     except ValueError:z[str(cap)][name]=[False,cap,'deferred','pin'];continue
     r=certified_linear_read(b,w,pin,q,laws,total_work_units=cap-p-pc,budget=FULL)
     assert r.work+p+pc<=cap and not r.execution_permitted and not r.write_permitted
     if r.complete:assert (r.result.status,{x.object:x.status for x in r.result.values})==expect
     else:assert r.result is None
     z[str(cap)][name]=[r.complete,r.work+p+pc,r.status,r.reason]
   rs.append(dict(seed=seed,trials=z))
  out[part]=rs
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),parts=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n')

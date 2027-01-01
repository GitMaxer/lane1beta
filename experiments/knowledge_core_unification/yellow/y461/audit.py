"""Archived actual Y456 event-lane carrier geometry, no new physical ticks.
Raw joined native after-cleanup context; carrier has fixed seed independent
of any source labels or factual values. No source-specific fitting.
"""
import argparse,json,gzip
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y456.audit import classify
from experiments.knowledge_core_unification.yellow.y437.audit import unpack
from .carrier import Carrier,combine

def metrics(rows):
    v=list(rows.items());within=[];cross=[]
    for i,(k,a) in enumerate(v):
        for l,b in v[i+1:]:
            (within if k[0]==l[0] else cross).append(float(np.linalg.norm(a-b)))
    return dict(within_max=max(within) if within else None,cross_min=min(cross) if cross else None,ratio=max(within)/min(cross) if within and cross and min(cross)>0 else None,separated=bool(within and cross and max(within)<min(cross)),classifier=classify(rows))
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[];carrier=Carrier.fixed()
 for file in a.inputs:
  x=json.loads(file.read_text());rp=file.with_suffix('.raw.jsonl.gz');assert sha256(rp.read_bytes()).hexdigest()==x['raw_sha'];look={(r['source_index'],r['prompt_index'],r['mode']):r for r in x['runs']};rows={n:{} for n in ('native_context','full_field','source_only','combined')};refusal={};total=0
  with gzip.open(rp,'rt') as raw:
   for line in raw:
    wire=line.rstrip('\n');r=json.loads(wire)
    if 'source_index' not in r:continue
    i,j,n=r['source_index'],r['prompt_index'],r['mode'];old=look[i,j,n];assert old['raw_sha']==sha256(wire.encode()).hexdigest();d=dict(old['receipt']);d['values']=None if d['values'] is None else bytes.fromhex(d['values']);d['eventful_ticks']=tuple(d['eventful_ticks']);receipt=Receipt(**d);total+=1
    if receipt.values is None:refusal[n]=refusal.get(n,0)+1;continue
    assert n=='event_temporal';p=unpack(r['cleanup'][-1]['out']).astype(float);z,meta=combine(carrier,receipt,p,source_pin=receipt.source_pin,packet_sha=receipt.packet_sha,generation=receipt.generation,native_sha=receipt.native_sha);rows['native_context'][i,j]=p;rows['full_field'][i,j]=np.frombuffer(receipt.values,'<f8');rows['source_only'][i,j]=z[32:];rows['combined'][i,j]=z
  assert total==len(look);res=dict(seed=x['seed'],no_new_physical_ticks=True,carrier_sha=carrier.sha,refusals=refusal,metrics={n:metrics(v) for n,v in rows.items()},actual_compact_sha=sha256(file.read_bytes()).hexdigest(),actual_raw_sha=x['raw_sha']);out.append(res);print(x['seed'],res['metrics'],flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()

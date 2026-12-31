"""Produce SHA-bound compact native trace ledger without dropping event identity.
Large raw FP32 arrays remain in the full private archive; compact ledger stores
shapes/hashes, actual score ranks, native update fields and every event marker.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np

def compact(input_path,output_path):
 h=sha256();rows=[];counts={}
 with input_path.open('rb') as f:
  for line in f:
   h.update(line);r=json.loads(line);kind=r['kind'];counts[kind]=counts.get(kind,0)+1
   for k in ('read','raw_features','w_before','w_after','w','q'):
    if k in r:
     a=np.asarray(r.pop(k),dtype='<f4');r[k+'_sha256']=sha256(a.tobytes()).hexdigest();r[k+'_shape']=list(a.shape)
   if 'physical'in r:
    for value in r['physical'].values():value.pop('vector',None)
   rows.append(r)
 raw='\n'.join(json.dumps(r,separators=(',',':'),allow_nan=False)for r in rows).encode()+b'\n';encoded=lzma.compress(raw,preset=3);output_path.write_bytes(encoded)
 return dict(raw_name=input_path.name,raw_bytes=input_path.stat().st_size,raw_sha256=h.hexdigest(),compact_name=output_path.name,compact_bytes=len(encoded),compact_sha256=sha256(encoded).hexdigest(),event_counts=counts)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True);rows=[]
 for x in a.inputs:
  rows.append(compact(x,a.out_dir/(x.name+'.compact.xz')));print(rows[-1],flush=True)
 a.manifest.write_text(json.dumps(rows,indent=2)+'\n')

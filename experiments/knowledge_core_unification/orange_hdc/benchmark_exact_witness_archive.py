import json,sys,hashlib,time,lzma
from pathlib import Path
import numpy as np
from exact_witness_archive import frame,restore,MODES

def run(p):
 raw=p.read_bytes();d=json.loads(raw);assert d['status']=='complete';source=hashlib.sha256(raw).hexdigest();out=[]
 for arm,a in d['arms'].items():
  xs=[];rows=[]
  def append(i,z):
   if 'feature'not in z:return
   x=np.asarray(z['feature'],dtype=np.float32);xs.append(x);rows.append(dict(id=i,feature_sha=z['feature_sha']))
  for i,l in enumerate(a['lessons']):
   for j,c in enumerate(l['credit']):
    if c.get('local')is not None:append(f'lesson/{i}/{l["sid"]}/{j}',c['local'])
  for phase,panel in a['evaluations'].items():
   for sid,q in panel.items():
    for i,z in enumerate(q['rows']):append(f'eval/{phase}/{sid}/{i}',z)
  X=np.stack(xs);results={}
  for mode in MODES:
   t=time.perf_counter();b,h,pay=frame(X,rows,source,mode);encode=time.perf_counter()-t;t=time.perf_counter();x,r=restore(b,b[-32:].hex(),source);decode=time.perf_counter()-t;assert x.tobytes()==X.tobytes()and r==rows;results[mode]=dict(frame=len(b),header=h,payload=pay,encode_s=encode,decode_s=decode,pin=b[-32:].hex())
  t=time.perf_counter();z=lzma.compress(X.tobytes(),preset=3);lz=time.perf_counter()-t;assert lzma.decompress(z)==X.tobytes();out.append(dict(arm=arm,rows=len(X),d=X.shape[1],raw_bytes=X.nbytes,lzma_payload=len(z),lzma_s=lz,results=results))
 return dict(source=p.name,source_sha=source,seed=d['seed'],arms=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')

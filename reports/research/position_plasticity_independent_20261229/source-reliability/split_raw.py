"""Split transparent large raw receipts by policy and verify byte-exact reassembly."""
import argparse,json,hashlib
from pathlib import Path
H=lambda b:hashlib.sha256(b).hexdigest()
def encode(v):return (json.dumps(v,allow_nan=False,separators=(',',':'))+'\n').encode()
def split(path,out):
 original=path.read_bytes();r=json.loads(original);keys=list(r);trials=r.pop('trials');out.mkdir(parents=True,exist_ok=True);chunks=[]
 for policy in r['policies']:
  data=[x for x in trials if x['policy']==policy];assert len(data)==12;name=f'{policy}.json';b=encode(data);(out/name).write_bytes(b);chunks.append(dict(policy=policy,path=name,sha256=H(b),trials=len(data)))
 header=dict(key_order=keys,metadata=r,chunks=chunks,original_sha256=H(original),original_bytes=len(original));(out/'metadata.json').write_bytes(encode(header));assert reassemble(out)==original
 return header
def reassemble(out):
 h=json.loads((out/'metadata.json').read_bytes());t=[]
 for c in h['chunks']:
  b=(out/c['path']).read_bytes();assert H(b)==c['sha256'];x=json.loads(b);assert len(x)==c['trials'] and all(z['policy']==c['policy'] for z in x);t.extend(x)
 data={k:t if k=='trials' else h['metadata'][k] for k in h['key_order']};b=encode(data);assert H(b)==h['original_sha256'] and len(b)==h['original_bytes'];return b
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
 for seed in (302,304):
  for b in (2,8):
   f=a.dir/f'{seed}_{b}.json';out=a.dir/'raw_split'/f'{seed}_{b}';h=split(f,out);print(seed,b,h['original_bytes'],h['original_sha256'])

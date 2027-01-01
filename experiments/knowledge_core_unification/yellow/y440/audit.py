"""Exact per-tick/per-column realized input audit; no inferred physiology equality."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from fractions import Fraction

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def check(x):
 assert x['rollback_exact'];by={}
 for r in x['runs']:
  assert r['complete'] and r['physical_ticks']==8
  source=r['source'];by.setdefault(source,{})[r['mode']]=r
 assert len(by)==4;matches=0;slots=0;exact=0;total=0;failed=[]
 for source,rr in by.items():
  a,b,s=(rr[k] for k in ('quantized','slot_sham','stock'));assert a['field_sha']==b['field_sha']==s['field_sha']
  same=True
  for zs in zip(a['rows'],b['rows'],s['rows']):
   assert all(len(q)==8 for q in zs)
   for ra,rb,rs in zip(*zs):
    slots+=1;aa,bb=unpack(ra['delivered']),unpack(rb['delivered']);ar,br=unpack(ra['realized']),unpack(rb['realized']);sr=unpack(rs['realized']);assert not sr.any()
    u=aa.astype('f8');v=bb.astype('f8');assert sum(Fraction(float(j)) for j in u.ravel())==sum(Fraction(float(j)) for j in v.ravel()) and np.count_nonzero(u)==np.count_nonzero(v)
    r1=ar.astype('f8').reshape(u.shape);r2=br.astype('f8').reshape(v.shape)
    for p,q in ((u,r1),(v,r2)):
     exact+=int(np.count_nonzero(p==q));total+=p.size
    if not (np.array_equal(u,r1) and np.array_equal(v,r2) and sum(Fraction(float(j)) for j in u.ravel())==sum(Fraction(float(j)) for j in v.ravel())):failed.append([source,ra['index'],ra['tick']]);same=False
   
  matches+=int(same)
 return dict(seed=x['seed'],matched_pairs=matches,attempts=len(by),slot_pairs=slots,exact_elementwise_realized=exact,total_coordinates=total,failed=failed,physical_ticks=sum(r['physical_ticks'] for r in x['runs']))

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[]
 for f in a.inputs:
  r=check(json.loads(f.read_text()));r['raw_sha']=sha256(f.read_bytes()).hexdigest();out.append(r);print(r,flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()

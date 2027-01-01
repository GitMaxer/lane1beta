"""Offline exact common-dose witnesses on checksum-checked Y438/Y439 archives.
No alternate interventions are actually executed. Prior treated x is not a
prospectively available sham anchor. No observed outcomes enter the solver.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
if __package__:
 from .common_dose import allocate_common
else:
 from common_dose import allocate_common

def unpack(v):
 b=bytes.fromhex(v['data'])
 if sha256(b).hexdigest()!=v['sha']:raise ValueError('archive hash')
 return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def rat(x):return None if x is None else [x.numerator,x.denominator]

def run(path,radius):
 x=json.loads(path.read_text());by={}
 if not x['rollback_exact']:raise ValueError('rollback')
 for r in x['runs']:
  if not r['complete']:raise ValueError('incomplete')
  by.setdefault(r['source'],{})[r['mode']]=r
 results=[]
 for source,rr in sorted(by.items()):
  a,b=(rr[k] for k in ('quantized','slot_sham'))
  if a['field_sha']!=b['field_sha'] or a['source_address']!=b['source_address']:raise ValueError('source join')
  rows=[]
  for z,(ar,br) in enumerate(zip(a['rows'],b['rows'],strict=True)):
   for ra,rb in zip(ar,br,strict=True):
    if ra['index']!=rb['index'] or ra['tick']!=rb['tick']:raise ValueError('slot join')
    xa,qa=unpack(ra['raw_input']),unpack(ra['delivered']);xb,qb=unpack(rb['raw_input']),unpack(rb['delivered'])
    # Compare exact recorded arithmetic, without using any downstream outcomes.
    olda=np.array_equal((xa.ravel()+qa.ravel())-xa.ravel(),qa.ravel());oldb=np.array_equal((xb.ravel()+qb.ravel())-xb.ravel(),qb.ravel())
    r=allocate_common(xa,qa,xb,qb,scope='offline_witness',radius=radius)
    alloc=r.allocations
    if alloc is not None:
     for old,raw,new in ((qa,xa,alloc[0]),(qb,xb,alloc[1])):
      assert np.array_equal(old>0,new>0) and np.array_equal((raw.ravel()+new.ravel())-raw.ravel(),new.ravel())
     assert r.common==sum(Fraction(float(v)) for v in alloc[0].ravel())==sum(Fraction(float(v)) for v in alloc[1].ravel())
    rows.append(dict(column=z,index=ra['index'],tick=ra['tick'],target=rat(r.target),old_exact=[bool(olda),bool(oldb)],status=r.status,reason=r.reason,common=rat(r.common),shift=rat(None if r.common is None else r.common-r.target),squared_distortion=rat(r.squared_distortion),states=r.states,attainable=r.attainable,overlap=r.overlap,steps=r.steps,lattice_certificate=None if r.lattice_certificate is None else [rat(v) for v in r.lattice_certificate],x_pins=r.x_pins,q_pins=r.q_pins))
  results.append(dict(source=source,field_sha=a['field_sha'],rows=rows))
 slots=[s for r in results for s in r['rows']]
 return dict(radius=radius,seed=x['seed'],raw_sha=sha256(path.read_bytes()).hexdigest(),slots=len(slots),baseline_exact=sum(all(s['old_exact']) for s in slots),exact_target=sum(s['status']=='exact_target' for s in slots),nearest_common=sum(s['status']=='nearest_common' for s in slots),refused=sum(s['status'] in ('no_common_total','bounded_refusal') for s in slots),baseline_failed=[dict(source=r['source'],**s) for r in results for s in r['rows'] if not all(s['old_exact'])],results=results)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--radius',type=int,default=16);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[]
 for path in a.inputs:
  r=run(path,a.radius);out.append(r);print({k:v for k,v in r.items() if k not in ('results','baseline_failed')},flush=True)
  for s in r['baseline_failed']:print({k:v for k,v in s.items() if k in ('source','column','index','old_exact','status','shift','states','attainable','overlap','lattice_certificate')},flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()

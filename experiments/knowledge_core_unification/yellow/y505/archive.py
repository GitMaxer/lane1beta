"""Archived current base/target arithmetic only. No new physical events,
no claim that new input would preserve later states or route success."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from ..y485.online import unpack
from .lattice import allocate,exact

def read(path):
 raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete';rows=[]
 for a in doc['attempts']:
  for rep,rr in a['representations'].items():
   for mode,arm in rr['arms'].items():
    for record in arm['records']:
     rc=record['receipt']
     for z,d in enumerate(rc['deliveries']):
      q=unpack(rc['decision']['targets'][z])
      if d is None or not np.any(q>0):continue
      x=unpack(d['base']).reshape(q.shape);u=unpack(d['configured']);stock=bool(d['status']=='exact');t=sum(map(exact,q),F(0));old_delta=sum((exact(v)-exact(p) for p,v in zip(x,x+u)),F(0));old_error=old_delta-t
      y,n=allocate(x,q);ok=n['status']=='exact';new_delta=sum((exact(v)-exact(p) for p,v in zip(x,y)),F(0))
      assert new_delta==F(*n['actual_total'])
      if ok:assert new_delta==t
      rows.append(dict(source=a['source'],representation=rep,mode=mode,zone=z,tick=rc['decision']['tick'],old=stock,old_exact_dyadic=stock and old_error==0,old_error=float(old_error),new_exact_dyadic=ok,new_error=n['max_error'],new_status=n['status'],old_receipt_sha=rc['chain'],new_sha=n['sha']))
 return dict(seed=doc['seed'],raw_sha=sha256(raw).hexdigest(),rows=rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 owners=[read(a.directory/f'{seed}.json') for seed in (28031,28033,28037)];rows=[r for o in owners for r in o['rows']]
 summary=dict(n=len(rows),old_configured_fp32_sum_exact=sum(r['old'] for r in rows),old_real_dyadic_sum_exact=sum(r['old_exact_dyadic'] for r in rows),new_exact_dyadic=sum(r['new_exact_dyadic'] for r in rows),rescue_old_numeric_refusal=sum(not r['old'] and r['new_exact_dyadic'] for r in rows),old_exact_new_refusal=sum(r['old_exact_dyadic'] and not r['new_exact_dyadic'] for r in rows),max_old_actual_error_success=max(abs(r['old_error']) for r in rows if r['old']),max_new_coordinate_error_success=max((r['new_error'] for r in rows if r['new_exact_dyadic']),default=0))
 a.out.write_text(json.dumps(dict(scope='archive math only, new language or physical route not established',summary=summary,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(summary)
if __name__=='__main__':main()

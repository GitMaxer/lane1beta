import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .learned import learn,random_projectors,metrics
from ..blue_wave17_content_credit.phase_probe import grouped

def run(native,trace):
 groups,free,probe=grouped(trace,native);out={}
 for i,arm in enumerate(native['arms']):
  rows=[r for r in groups[i,max(w for a,w in groups if a==i)]if r['eventful']];onset=[r for r in rows if r['onset']];st=[r for r in rows if not r['onset']];gs=sorted({r['group']for r in onset},key=lambda g:sha256(str(g).encode()).hexdigest());assert len(gs)==6
  # Split by hashed source inventory only, not target labels/outcomes. Six
  # overlapping prompt sources split 3/3; physical phase is given by native.
  fit=set(gs[:3]);cal=set(gs[3:]);arr=lambda rows,groups:np.asarray([r['read']for r in rows if r['group']in groups],float)
  a,b=arr(onset,fit),arr(st,fit);c,d=arr(onset,cal),arr(st,cal);ps=learn(a,b);m={'learned':metrics(c,d,ps)}
  # Multiple independent masks and Haar controls, all exact same rank/budget.
  control=[]
  for s in (11971,11981,11987,11989,11999):
   control.append(dict(seed=s,coordinate=metrics(c,d,random_projectors(s)),haar=metrics(c,d,random_projectors(s,haar=True))))
  out[arm]=dict(fit_on=len(a),fit_stop=len(b),cal_on=len(c),cal_stop=len(d),fit_groups=[list(g)for g in gs[:3]],cal_groups=[list(g)for g in gs[3:]],fit=metrics(a,b,ps),cal=m['learned'],controls=control,native_ticks_added=0,live_write=False)
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(json.loads(a.native.read_text()),[json.loads(s)for s in a.trace.read_text().splitlines()]);a.out.write_text(json.dumps(r,indent=2));print({k:(v['fit'],v['cal'],[x['coordinate']['joint_energy']for x in v['controls']])for k,v in r.items()})

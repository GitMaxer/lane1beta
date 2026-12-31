import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .learned import learn,metrics,random_projectors
from .source_geometry import learn_source,source_metrics
from ..blue_wave17_content_credit.phase_probe import grouped

def run(native,trace):
 groups,free,probe=grouped(trace,native);out={}
 for i,arm in enumerate(native['arms']):
  rows=[r for r in groups[i,max(w for a,w in groups if a==i)]if r['eventful']];onset=[r for r in rows if r['onset']];st=[r for r in rows if not r['onset']];gs=sorted({r['group']for r in onset},key=lambda g:sha256(str(g).encode()).hexdigest());assert len(gs)==6
  fit=set(gs[:3]);cal=set(gs[3:]);arr=lambda rows,groups:np.asarray([r['read']for r in rows if r['group']in groups],float);ids=lambda rows,groups:tuple(r['group']for r in rows if r['group']in groups)
  a,b=arr(onset,fit),arr(st,fit);c,d=arr(onset,cal),arr(st,cal);fg=ids(onset,fit);cg=ids(onset,cal);sources=learn_source(a,b,fg,balance=1.);energy=learn(a,b);ps={'source':sources,'energy':energy};ps.update({f'random{s}':random_projectors(s)for s in (11971,11981,11987,11989,11999)})
  out[arm]={k:dict(phase=metrics(c,d,v),source=source_metrics(c,cg,v))for k,v in ps.items()}
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(json.loads(a.native.read_text()),[json.loads(s)for s in a.trace.read_text().splitlines()]);a.out.write_text(json.dumps(r,indent=2));print({k:{a:(v['phase']['joint_energy'],v['source']['source_correct'],v['source']['between_within_ratio'])for a,v in b.items()}for k,b in r.items()})

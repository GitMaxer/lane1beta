"""Detached actual HKB typed append fields + archived observed numeric stress.
No native delivery, lexical generation or physical tick. Genuine A/B/C registry
and separate previously observed Y487 numeric trajectories in their source world.
"""
import argparse,json,math,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,record
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y464.append_chart import start as chart_start,append as chart_append
from ..y474.run import fixture
from ..y466.capture import make_core as typed_core,key
from ..y459.capture import make_core as registry_core
from .append_bridge import start,extend,Protected

def refit(chart,x):
 f=np.stack([e.qualified.packet.h().ravel() for e in chart.entries],axis=1);q=np.stack([e.vector() for e in chart.entries],axis=1);return q@np.linalg.pinv(f)@x

def genuine(seed,assets):
 body,m,states,src,_,_=fixture(seed);core,lex,_=typed_core(seed,assets,m,src);rng=np.random.default_rng(seed+495);c=chart_start(core,lex,m);b=start(c,core,lex,m);rows=[];prior=[]
 try:
  for i,s in enumerate(src):
   if i:record(body,'obs-'+s['id'],s['id'],states[s['id']]);m=m.refresh()
   cc=chart_append(c,core,lex,m,key(s['id']));extra=[]
   if i:
    old=c.entries[-1].qualified.packet.h().ravel();mask=old>0
    for j in range(2):
     r=old.copy();r[mask]+=rng.uniform(-1e-5,1e-5,int(mask.sum()));extra.append(Protected.capture(r,f'synthetic_{seed}_{i}_{j}','synthetic_stress'));prior.append(r)
   z,meta=extend(b,cc,core,lex,m,extra_protected=extra);base,_=extend(b,cc,core,lex,m);stress=max((float(np.max(abs(refit(cc,r)-b.apply(r)))) for r in prior),default=0.);ordinary=max((float(np.max(abs(base.apply(r)-b.apply(r)))) for r in prior),default=0.);protected=max((float(np.max(abs(z.apply(r)-b.apply(r)))) for r in prior),default=0.);rows.append(dict(source=s['id'],generation=m.generation,chart_sha=cc.map_sha,**meta,stress_rows=len(prior),refit_old_stress_drift=stress,unprotected_append_old_stress_drift=ordinary,protected_append_old_stress_drift=protected,bridge_sha=z.identity));c,b=cc,z
  return dict(seed=seed,scope='genuine typed registry A/B/C source record additions; synthetic perturbations explicitly detached; zero native ticks',rows=rows)
 finally:core.close()

def numeric(seed,assets,directory):
 p=directory/f'{seed}.json';raw=p.read_bytes();doc=json.loads(raw);w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);core,lex,_=registry_core(seed,assets,w,m);c=chart_start(core,lex,m);b=start(c,core,lex,m);prior=[];rows=[];last=None
 try:
  for a in doc['attempts']:
   i=a['source'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));packet=q.validate(m);assert packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin'];r=a['arms']['correct']['field'];
   if r['status']!='qualified_support_assisted':continue
   measured=np.asarray(r['values']).ravel();assert np.max(abs(measured-packet.h().ravel()))<=1e-4;cc=chart_append(c,core,lex,m,q.address);extra=[] if last is None else [last];
   if last is not None:prior.append(np.frombuffer(last.vector,dtype='<f8'))
   z,meta=extend(b,cc,core,lex,m,extra_protected=extra);base,_=extend(b,cc,core,lex,m);rows.append(dict(source=i,source_pin=packet.source_pin,field_sha=packet.h_sha,**meta,prior_measured_count=len(prior),refit_old_measured_drift=max((float(np.max(abs(refit(cc,x)-b.apply(x)))) for x in prior),default=0.),unprotected_append_drift=max((float(np.max(abs(base.apply(x)-b.apply(x)))) for x in prior),default=0.),protected_append_drift=max((float(np.max(abs(z.apply(x)-b.apply(x)))) for x in prior),default=0.),bridge_sha=z.identity));last=Protected.capture(measured,a['arms']['correct']['chain'],'detached_observed_numeric');c,b=cc,z
  return dict(seed=seed,raw_sha=sha256(raw).hexdigest(),scope='actual archived physical numeric vectors from Y487 same typed field proof; new read-only chart, not current live physical receipt, no new ticks',rows=rows)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=dict(genuine=[genuine(s,a.assets) for s in (27641,27643,27647)],archived=[numeric(s,a.assets,a.directory) for s in (27941,27943,27947)]);a.out.write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n');print([[[(v.get('source'),v.get('old_output_max_drift'),v.get('refit_old_measured_drift'),v.get('protected_append_drift')) for v in x['rows']] for x in r] for r in rows.values()])
if __name__=='__main__':main()

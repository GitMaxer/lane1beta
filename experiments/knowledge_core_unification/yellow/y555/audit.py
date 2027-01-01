"""Exact prior Y545 common route replay plus actual equal-window physiology.
Physical tails are real neutral stock ticks; no source field inferred from tail.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,event_pair
from experiments.knowledge_core_unification.yellow.y554.archive import stats
def eq(a,b):return digest(a)==digest(b)
def fit(x):return {k:dict({kk:vv for kk,vv in v.items() if kk!='owner_sha'},report={kk:vv for kk,vv in v['report'].items() if kk!='seconds'}) for k,v in x.items()}
def phys(p,t):
 assert p['clock']==[t,t]
 out={}
 for k in ('atp','ado','zone_load','effective_load','previous_load','previous_ca'):
  a=unpack(p[k]).astype('f8');assert a.shape==(2,) and np.isfinite(a).all() and np.all(a>=0);out[k]=a
 return out
def metrics(v):
 start=v['start'][0];rows=[r['receipt']['frame'] for r in v['records']]+[r['frame'] for r in v['tail']]
 pp=[r['phys_after'] for r in v['records']]+[r['phys_after'] for r in v['tail']]
 assert len(rows)==len(pp)==v['physical_ticks'] and [r['tick'] for r in rows]==list(range(start+1,start+1+len(rows)))
 assert v['route_final_clocks']==[start+v['route_ticks']]*2 and v['final_clocks']==[start+v['physical_ticks']]*2
 assert v['tail_ticks']==len(v['tail']) and v['physical_ticks']==v['route_ticks']+v['tail_ticks'] and v['tail_ticks']==max(0,16-v['route_ticks']) and v['fixed_window']==(len(rows)==16)
 assert all(r['scope']=='actual_neutral_stock_tail_no_sidecar' for r in v['tail']) and len({r['input_sha'] for r in v['tail']})<=1
 initial=phys(v['initial_phys'],start);x=[phys(p,r['tick']) for p,r in zip(pp,rows,strict=True)]
 s=stats(rows);s.update(initial_atp=initial['atp'].tolist(),initial_ado=initial['ado'].tolist(),final_atp=x[-1]['atp'].tolist(),final_ado=x[-1]['ado'].tolist(),effective_load_sum=np.stack([a['effective_load'] for a in x]).sum(axis=0).tolist(),previous_load_sum=np.stack([a['previous_load'] for a in x]).sum(axis=0).tolist(),after_atp_mean=float(np.stack([a['atp'] for a in x]).mean()),after_ado_mean=float(np.stack([a['ado'] for a in x]).mean()))
 return s

def audit(old,new):
 a=json.loads(old.read_bytes());b=json.loads(new.read_bytes())
 assert a['seed']==b['seed'] and a['status']==b['status'] and eq(fit(a['fit']),fit(b['fit']))
 out=dict(seed=b['seed'],status=b['status'],old_archive_sha=hashlib.sha256(old.read_bytes()).hexdigest(),archive_sha=hashlib.sha256(new.read_bytes()).hexdigest(),committed=b['physical_ticks'],speculative=b['preview_ticks'],sources=[])
 if b['status']!='complete':assert a['physical_ticks']==b['physical_ticks'];return out
 assert all(a[k]==b[k] for k in ('D_clock','D_rng_sha','D_projector_sha','frozen_weight_sha','chart_sha'))
 tc=ts=0
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  assert all(x[k]==y[k] for k in ('source','source_name','source_pin','field_sha')) and eq(x['representations']['common']['plan'],y['plans']['fixed'])
  o=dict(source=y['source'],arms={});out['sources'].append(o);baselines=set();initial=[]
  for mode,v in y['arms'].items():
   u=x['representations']['common']['arms'][mode];assert all(eq(u[k],v[k]) for k in ('start','status','terminal','route_ticks','preview_ticks','spent','tonic_spent_units','cursor','chain','h_unchanged','field'))
   baselines.add(v['baseline']);initial.append(v['initial_phys']);exact=0
   for r,s in zip(u['records'],v['records'],strict=True):
    assert all(eq(r[k],s[k]) for k in ('pre','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal'))
    assert s['group_verified']==dict(sha=s['pre_sha'],weight=b['frozen_weight_sha'],rng=s['pre_rng'],clock=[s['receipt']['decision']['tick']-1]*2,snapshot_sha=s['snapshot_sha'],source_unchanged=True,same_life=True)
    for c,d in zip(r['candidates'],s['candidates'],strict=True):
     assert eq({k:v for k,v in c.items() if k not in ('restored','guard_seconds')},{k:v for k,v in d.items() if k not in ('restored','guard_seconds')})
     assert d['restored']['snapshot_sha']==s['snapshot_sha'] and d['restored']['rng']==s['pre_rng'] and d['restored']['same_life']
     exact+=1
   assert exact==v['preview_ticks']
   o['arms'][mode]=dict(route=v['route_ticks'],tail=v['tail_ticks'],physical=v['physical_ticks'],speculative=v['preview_ticks'],field=v['field']['status'],error=v['field']['max_error'],mass=v['spent'],tonic=v['tonic_spent_units'],same_prior_route=True,physiology=metrics(v))
   tc+=v['physical_ticks'];ts+=v['preview_ticks']
  assert len(baselines)==1 and all(eq(initial[0],x) for x in initial[1:])
  s=o['arms']['preview_stock'];t=o['arms']['preview_active']
  o['comparison']=dict(same_window=s['physical']==t['physical']==16,same_mass=F(*s['mass'])==F(*t['mass']),same_completed_field=s['field']==t['field']=='qualified_support_assisted',both_exact_start=True)
 assert tc==b['carrier_committed'] and ts==b['preview_ticks']
 return out
if __name__=='__main__':print(json.dumps(audit(*[Path(x) for x in sys.argv[1:]]),indent=2))

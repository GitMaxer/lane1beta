"""Independent nested causal receipt replay. Speculative next state is
reconstructed only for candidate checking, never installed as actual.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction
from experiments.knowledge_core_unification.yellow.y485.online import Plan,Batch,begin,propose,transition,digest,verify_plan
from experiments.knowledge_core_unification.yellow.y509.budget import verify
from experiments.knowledge_core_unification.yellow.y542.horizon import choose
from experiments.knowledge_core_unification.yellow.y527.run import CarrierPolicy

def plan_from(x):
 x=dict(x);x['batches']=tuple(tuple(Batch(**dict(b,positions=tuple(b['positions']),branches=tuple(b['branches']),electrodes=tuple(b['electrodes']),mass=tuple(b['mass']))) for b in a) for a in x['batches'])
 for k in ('electrodes','gains'):x[k]=tuple(tuple(z) for z in x[k])
 for k in ('map_pins','width','nominal','budget'):x[k]=tuple(x[k])
 p=Plan(**x);assert verify_plan(p);return p

def replay(p,s,pre,ss,raw,spent0,candidate=None):
 pp=[dict(v,safe=v['safe'] and z in ss) for z,v in enumerate(pre)]
 d=propose(p,s,CarrierPolicy(),pp,tick=s.next_tick,mode='correct')
 assert digest(d)==digest(raw['receipt']['decision'])
 ns,r=transition(p,s,d,raw['receipt']['deliveries'],raw['receipt']['frame'],raw['receipt']['readback'])
 assert digest(r)==digest(raw['receipt'])
 if candidate is not None:
  assert digest(raw)==candidate['sha']
  assert candidate['status']==('qualified' if all(r['qualified'][z] for z in ss) and not raw['fatal'] else 'refused')
  m=sum((Fraction(*v['mass']) for v in r['deliveries'] if v is not None),Fraction())
  assert m==Fraction(*candidate['cost_branch']) and raw['tonic_spent_units']-spent0==candidate['cost_tonic']
 return ns

def audit(old,new):
 a=json.loads(old.read_bytes());b=json.loads(new.read_bytes());assert a['seed']==b['seed'] and a['status']==b['status']
 def fit(x):return {k:dict({kk:vv for kk,vv in v.items() if kk!='owner_sha'},report={kk:vv for kk,vv in v['report'].items() if kk!='seconds'}) for k,v in x.items()}
 assert digest(fit(a['fit']))==digest(fit(b['fit']))
 out=dict(seed=b['seed'],status=b['status'],old_archive_sha=hashlib.sha256(old.read_bytes()).hexdigest(),new_archive_sha=hashlib.sha256(new.read_bytes()).hexdigest(),committed=b['physical_ticks'],speculative=b['preview_ticks'],arms=[])
 if b['status']!='complete':return out
 assert all(a[k]==b[k] for k in ('D_clock','D_rng_sha','D_projector_sha','frozen_weight_sha','chart_sha'))
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  assert all(x[k]==y[k] for k in ('source','source_name','field_sha','source_pin','plans'))
  p=plan_from(y['plans']['fixed']);v=y['arms']['preview_horizon2'];u=x['arms']['preview_stock'];s=begin(p,v['start'][0]);parent_count=child_count=sel=wait=0;spent=0
  for r in v['records']:
   for c in r['candidates']:
    ss=tuple(c['subset']);assert c['restored']['sha']==r['pre_sha'] and c['restored']['rng']==r['pre_rng'] and c['restored']['clock']==[s.next_tick-1]*2 and c['restored']['weight']==b['frozen_weight_sha']
    ns=replay(p,s,r['pre'],ss,c['raw'],spent,c);parent_count+=1
    for f in c['second']:
     assert c['status']=='qualified' and ns.status=='running'
     assert f['restored']['sha']==f['pre_sha'] and f['restored']['rng']==f['pre_rng'] and f['restored']['clock']==f['pre_clock']==[ns.next_tick-1]*2 and f['restored']['weight']==b['frozen_weight_sha']
     replay(p,ns,f['pre'],tuple(f['subset']),f['raw'],c['raw']['tonic_spent_units'],f);child_count+=1
   chosen,future=choose(r['candidates'])
   assert r['selected']==(chosen['subset'] if chosen is not None else None)
   assert r['lazy']['selected_future']==(future['subset'] if future else None)
   actual={k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')}
   if chosen is not None:
    assert digest(actual)==chosen['sha'];sel+=1;wait+=not bool(chosen['subset'])
   s=replay(p,s,r['pre'],tuple(r['selected'] or ()),actual,spent);spent=actual['tonic_spent_units']
  assert s.chain==v['chain'] and list(s.cursor)==v['cursor'] and list(s.spent)==v['spent'] and parent_count+child_count==v['preview_ticks'] and s.index==v['route_ticks']
  if v['terminal'] is not None:assert verify(v['terminal']) and v['terminal']['status']=='terminal_budget_refusal'
  else:assert s.status==v['status']
  out['arms'].append(dict(source=y['source'],old_field=u['field']['status'],new_field=v['field']['status'],new_error=v['field']['max_error'],old_committed=u['route_ticks'],new_committed=v['route_ticks'],old_speculative=u['preview_ticks'],new_speculative=v['preview_ticks'],first=parent_count,second=child_count,selected_actual_exact=sel,wait_chosen=wait,old_mass=u['spent'],new_mass=v['spent'],old_wall=u['wall_seconds'],new_wall=v['wall_seconds']))
 return out
if __name__=='__main__':print(json.dumps(audit(*[Path(x) for x in sys.argv[1:]]),indent=2))

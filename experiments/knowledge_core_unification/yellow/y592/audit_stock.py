"""Independent four-zone controlled initial chemistry replay; same physical validation as Y558."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,exact_sum,pair,unpair
from experiments.knowledge_core_unification.yellow.y503.audit import inverse
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,pending,choices,propose,events,transition,lazy
from experiments.knowledge_core_unification.yellow.y558.run import safety
def eq(a,b):return digest(a)==digest(b)
def raw(r):return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch')}
def tree(t):
 return SimpleNamespace(**{**{k:torch.from_numpy(unpack(t[k]).copy()) for k in ('w_syn','mask','cascade')},'w_branch_cascade':torch.from_numpy(unpack(t['cascade']).copy()),'d':t['d'],'k':t['k'],'enable_deep_7level':t['enable_deep_7level']})
from experiments.knowledge_core_unification.yellow.y592.guard import verify_cert,admit_actual

def audit_arm(doc,q,m,g,cs,p,mode,v):
 x=bind(q,m,g);trees=doc["trees"]
 assert v['h_unchanged'] and isinstance(v['baseline'],str) and len(v['baseline'])==64
 s=start(p,v['start'][0]);assert v['start']==doc['rest_clock'];n=sel=invcount=groups=0;values=np.zeros_like(x);seen=np.zeros(x.shape,bool);ez=set();shadows=0;active_sets=set();empty_count=0
 def replay(pre,ss,rr):
  nonlocal invcount
  d=propose(p,s,tuple(pre),tuple(ss),mode);r=rr['receipt'];assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,p.active_cap);sp=unpack(f['spikes'])
  assert set(f['active'])=={z for z,l in enumerate(rr['local_rows']) if l is not None}
  for z in range(4):
   l=rr['local_rows'][z];br=rr['branch_rows'][z];delivery=r['deliveries'][z];measured=rr['measured_branch'][z]
   if l is not None:assert l['tick']==[s.next_tick]*2 and np.array_equal(unpack(l['native_s']),sp[z]) and np.all(unpack(l['stock_tonic'])==1.5)
   if br is not None:
    assert br['tick']==[s.next_tick]*2 and br['chemistry']['tick']==s.next_tick
    if br.get('refused_current_chemistry'):assert delivery is None and np.any(unpack(d['targets'][z])>0) and not safety(br['chemistry'])[z]
    else:assert delivery is not None and np.array_equal(unpack(br['raw_input']),unpack(delivery['base']))
   if delivery is not None and np.any(unpack(delivery['realized'])>0):
    assert br is not None and safety(br['chemistry'])[z] and l is not None
    try:iv=inverse(trees[z],br)[list(cs[z].actual_branches)]
    except ValueError:assert measured is None and 'readback_refusal' in br
    else:assert measured is not None and np.max(np.abs(iv-np.asarray(measured)))<=1e-12;invcount+=1
   else:assert measured is None
   assert eq(r['readback'][z],measured if ev[z] else None)
  ns,rrr=transition(p,s,d,r['deliveries'],f,r['readback']);assert eq(rrr,r)
  return ns
 for i,r in enumerate(v['records']):
  pre=safety(r['pre_chemistry']);assert list(pre)==r['safe'] and r['pre_chemistry']['tick']==s.next_tick-1
  clock=[s.next_tick-1]*2
  assert r['group_verified']==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True);groups+=1
  def check(c):
   nonlocal n
   st=c['restored'];assert st==dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=clock,same_life=True) and c['physical_authority'] is False
   rr=c['raw'];ns=replay(pre,c['subset'],rr);assert digest(rr)==c['sha'];mass=sum((unpair(d['mass']) for d in rr['receipt']['deliveries'] if d is not None),F(0));assert mass==unpair(c['cost_branch'])
   assert c['status']==('qualified' if all(rr['receipt']['qualified'][z] for z in c['subset']) else 'refused');n+=1
   return c
  rr=raw(r)
  if r['empty_frontier'] is not None:
   assert r['shadow'] is None and not r['candidates'] and r['selected'] is None and not choices(p,s,pre) and r['lazy']==dict(tested=[],skipped=[])
   assert verify_cert(r['empty_frontier'],p,s,r['pre_chemistry'],mode,r['group_verified'],q.packet.source_pin,q.packet.h_sha)
   ns=admit_actual(r['empty_frontier'],p,s,r['pre_chemistry'],mode,r['group_verified'],q.packet.source_pin,q.packet.h_sha,rr,tonic_units=0)
   s=replay(pre,(),rr);assert s==ns;empty_count+=1
   co=r['post_empty_commit'];assert co['weight']==doc['frozen_weight_sha'] and co['source_unchanged'] and co['same_life'] and co['clock']==[clock[0]+1]*2
   if i+1<len(v['records']):assert all(co[k]==v['records'][i+1][j] for k,j in [('sha','pre_sha'),('rng','pre_rng')])
  else:
   assert r['post_empty_commit'] is None
   shadow=check(r['shadow']);shadows+=1;assert shadow['subset']==[] and not any(shadow['raw']['receipt']['qualified']) and unpair(shadow['cost_branch'])==0
   active=tuple(shadow['raw']['receipt']['frame']['active']);active_sets.add(active)
   sp=[x for x in choices(p,s,pre) if set(x['subset'])<=set(active)];cand={tuple(c['subset']):c for c in r['candidates']}
   def ec(x):
    c=check(cand[x['subset']]);assert tuple(c['raw']['receipt']['frame']['active'])==active;return c
   chosen,proof=lazy(sp,ec);assert eq(proof,r['lazy']) and (chosen['subset'] if chosen else None)==r['selected'] and set(map(tuple,proof['tested']))==set(cand)
   assert digest(rr)==(chosen or shadow)['sha'] and tuple(rr['receipt']['frame']['active'])==active;sel+=1
   s=replay(pre,tuple(r['selected'] or ()),rr)
  for z,j in enumerate(rr['receipt']['decision']['batches']):
   if j is None or not rr['receipt']['qualified'][z]:continue
   ba=p.batches[z][j];ez.add(z)
   for pos,k in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];values[z,pos]=rr['receipt']['readback'][z][k]/p.scale;seen[z,pos]=True
 assert s.index==v['route_ticks']==len(v['records']) and n==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent'] and list(s.cursor)==v['cursor']
 if v['terminal'] is not None:assert eq(pending(p,s),v['terminal']) and v['terminal']['terminal']
 else:assert s.status==v['status']
 err=float(np.max(abs(values-x)));qualified=bool(s.status=='support_complete' and np.array_equal(seen,x>0) and err<=1e-4);f=v['field'];assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
 if qualified:assert inverse_numeric(q,m,g,values,seen)['status']=='detached_numeric_only'
 result=dict(committed=s.index,speculative=n,shadow=shadows,selected_exact=sel,inverse_checks=invcount,groups=groups,empty_frontier_commits=empty_count,field=f['status'],max_error=err,observed=f['observed'],required=f['required'],evidence_zones=sorted(ez),active_sets=[list(a) for a in sorted(active_sets)],mass=v['spent'],baseline=v['baseline'])
 return result

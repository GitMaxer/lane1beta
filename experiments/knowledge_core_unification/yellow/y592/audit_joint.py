"""Independent archived native four-zone joint-action qualification audit.
Local comparator input/pool hashes are compared across actual same-root
witnesses, not reconstructed from unpublished owner tensor contents.
Actual branch inverse independently recomputed from local tree witness.
"""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,exact_sum,pair,unpair
from experiments.knowledge_core_unification.yellow.y503.audit import inverse
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,pending,choices,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y560.audit import audit_arm
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,before_apply,after_apply,stock_receipt,actual_local_group,exact_lazy,verify_prepared

from experiments.knowledge_core_unification.yellow.y592.guard import verify_cert,admit_actual

def raw(r):
 return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','stock_rows','joint_local_group','actual_tonic_units','stage_sha')}

def joint_audit(doc,q,m,g,cs,p,mode,v):
 assert v['h_unchanged'] and v['start']==doc['rest_clock'];s=start(p,v['start'][0]);x=bind(q,m,g);seen=np.zeros(x.shape,bool);values=np.zeros_like(x)
 totals=dict(shadow=0,stock_probe=0,active_preview=0,committed=0,stock_locals=0,actual_local_checks=0,branch_inverse=0,selected_exact=0,groups=0,positive_tonic_commits=0,conditional_refusals=0,active_refusals=0,stock_refusals=0,empty_frontier_commits=0)
 spent=0;zones=set()
 def replay(rr,pre,ss,scope,prepared=None,probe=False):
  d=propose(p,s,tuple(pre),tuple(ss),mode);r=rr['receipt'];assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,p.active_cap);sp=unpack(f['spikes'])
  assert eq(scope,asdict(Scope(scope['owner_sha'],scope['root_sha'],d['sha'],d['tick'],4,'observed_current')))
  assert set(f['active'])=={z for z,l in enumerate(rr['local_rows']) if l is not None}
  rows=[None]*4;after=[None]*4;charge=F(0)
  for z in range(4):
   l=rr['local_rows'][z];br=rr['branch_rows'][z];de=r['deliveries'][z];measured=rr['measured_branch'][z]
   if br is not None:
    assert br['tick']==[s.next_tick]*2 and br['chemistry']['tick']==s.next_tick and br['tree_sha']==cs[z].tree_sha
    if br.get('refused_current_chemistry'):assert de is None and np.any(unpack(d['targets'][z])>0) and not safety(br['chemistry'])[z]
    else:assert de is not None and np.array_equal(unpack(br['raw_input']),unpack(de['base']))
   if de is not None and np.any(unpack(de['realized'])>0):
    assert br is not None and safety(br['chemistry'])[z] and l is not None
    try:iv=inverse(doc['trees'][z],br)[list(cs[z].actual_branches)]
    except ValueError:assert measured is None and 'readback_refusal' in br
    else:assert measured is not None and np.max(np.abs(iv-np.asarray(measured)))<=1e-12;totals['branch_inverse']+=1
   else:assert measured is None
   if l is None:continue
   assert l['tick']==[s.next_tick]*2 and l['chemistry']['tick']==s.next_tick and np.array_equal(unpack(l['native_s']),sp[z]) and np.all(unpack(l['stock_tonic'])==1.5)
   u=unpack(l['actual_tonic']).reshape(-1);actual=unpack(l['native_s']).reshape(-1)>0;gap=(unpack(l['native_v_s_pre_reset']).astype('f4')-unpack(l['native_theta_eff']).astype('f4')).reshape(-1)
   charge+=sum(((F(float(w))-F(1.5))*256 for w in u),F(0))
   positive=bool(z in ss and de is not None and de['status']=='exact' and np.any(unpack(de['realized'])>0));assert l['positive_branch_witness']==positive
   if l['pre'] is not None:
    pr=l['pre'];assert positive and eq(pr['scope'],scope) and eq(pr['chem'],l['chemistry']) and pr['zone']==z
   if probe and l['pre'] is not None:
    rows[z]=stock_receipt(l['pre'],u,actual,gap,positive_branch_witness=positive);totals['stock_locals']+=1
   if prepared is not None and z in ss:
    approval=before_apply(prepared,Scope(**scope),z,l['pre']);assert eq(approval,l['approval'])
    if approval['status']=='conditional_tonic_for_current_native_preview':
     after[z]=after_apply(prepared,approval,u,actual,gap);assert eq(after[z],l['after']);totals['actual_local_checks']+=1
    else:assert np.all(u==1.5) and l['after'] is None
   else:assert np.all(u==1.5) and l['approval'] is None and l['after'] is None
  assert eq(rows,rr['stock_rows'])
  group=actual_local_group(prepared,after) if prepared is not None else None
  assert eq(group,rr['joint_local_group']) and rr['stage_sha']==(prepared['sha'] if prepared else None)
  units=int(charge) if charge.denominator==1 else None
  assert units==rr['actual_tonic_units']
  for z in range(4):assert eq(r['readback'][z],rr['measured_branch'][z] if ev[z] and (group is None or group['verified']) else None)
  ns,rrr=transition(p,s,d,r['deliveries'],f,r['readback']);assert eq(rrr,r)
  return ns
 for i,r in enumerate(v['records']):
  pre=safety(r['pre_chemistry']);assert list(pre)==r['safe'] and r['pre_chemistry']['tick']==s.next_tick-1
  clock=[s.next_tick-1]*2;shared=SharedLimits(doc['tick_units'],doc['cumulative_units'],spent,'local');assert eq(asdict(shared),r['shared'])
  assert r['group_verified']==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True);totals['groups']+=1
  def check(c,ss,phase,prepared=None,probe=False):
   assert c['restored']==dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=clock,same_life=True) and c['physical_authority'] is False
   scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],propose(p,s,pre,ss,mode)['sha'],s.next_tick,4,'observed_current'));assert eq(scope,c['scope'])
   replay(c['raw'],pre,ss,scope,prepared,probe);assert digest(c['raw'])==c['sha'];totals[phase]+=1
  if r['empty_frontier'] is not None:
   assert r['shadow'] is None and not r['candidates'] and r['selected'] is None and not choices(p,s,pre) and r['lazy']==dict(tested=[],skipped=[])
   assert verify_cert(r['empty_frontier'],p,s,r['pre_chemistry'],mode,r['group_verified'],q.packet.source_pin,q.packet.h_sha)
   rr=raw(r);ns=admit_actual(r['empty_frontier'],p,s,r['pre_chemistry'],mode,r['group_verified'],q.packet.source_pin,q.packet.h_sha,rr,tonic_units=rr['actual_tonic_units'])
   scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],propose(p,s,pre,(),mode)['sha'],s.next_tick,4,'observed_current'))
   s=replay(rr,pre,(),scope);assert s==ns;totals['committed']+=1;totals['empty_frontier_commits']+=1
   co=r['post_empty_commit'];assert co['weight']==doc['frozen_weight_sha'] and co['source_unchanged'] and co['same_life'] and co['clock']==[clock[0]+1]*2
   if i+1<len(v['records']):assert all(co[k]==v['records'][i+1][j] for k,j in [('sha','pre_sha'),('rng','pre_rng')])
  else:
   assert r['post_empty_commit'] is None
   sh=r['shadow'];check(sh,(),'shadow');assert sh['raw']['actual_tonic_units']==0 and not any(sh['raw']['receipt']['qualified'])
   active=tuple(sh['raw']['receipt']['frame']['active']);spec=[z for z in choices(p,s,pre) if set(z['subset'])<=set(active)];cand={tuple(c['subset']):c for c in r['candidates']}
   def eval_c(z):
    c=cand[z['subset']];stock=c['stock_probe'];check(stock,z['subset'],'stock_probe',probe=True);assert tuple(stock['raw']['receipt']['frame']['active'])==active
    prepared=prepare(Scope(**stock['scope']),stock['raw']['stock_rows'],z['subset'],tuple(LocalLimits() for _ in range(4)),shared)
    assert eq(prepared,c['prepared']) and verify_prepared(c['prepared'])
    if prepared['status']!='prepared_full_conditional':
     assert c['execution_kind'] is None and c['active_preview'] is None and c['status']=='refused' and eq(c['raw'],stock['raw']);totals['conditional_refusals']+=1;return c
    if prepared['joint']['selected_units']==0:
     assert c['execution_kind']=='stock' and c['active_preview'] is None;a=stock
    else:
     assert c['execution_kind']=='joint' and c['active_preview'] is not None;a=c['active_preview'];check(a,z['subset'],'active_preview',prepared=prepared)
    ar=a['raw'];rec=ar['receipt'];assert tuple(rec['frame']['active'])==active and eq(ar,c['raw']) and a['sha']==c['sha']
    local_ok=ar['joint_local_group']['verified'] if c['execution_kind']=='joint' else True
    ok=bool(local_ok and all(rec['qualified'][k] for k in z['subset']) and ar['actual_tonic_units']==prepared['joint']['selected_units'])
    assert c['status']==('qualified' if ok else 'refused')
    mass=sum((unpair(k['mass']) for k in rec['deliveries'] if k is not None),F(0));assert mass==unpair(c['cost_branch']) and ar['actual_tonic_units']==c['cost_tonic']
    if not ok:totals['active_refusals' if c['execution_kind']=='joint' else 'stock_refusals']+=1
    return c
   chosen,proof=exact_lazy(spec,eval_c);assert eq(proof,r['lazy']) and (chosen['subset'] if chosen else None)==r['selected'] and set(map(tuple,proof['tested']))==set(cand)
   rr=raw(r);sel=chosen or sh;assert digest(rr)==sel['sha'] and tuple(rr['receipt']['frame']['active'])==active
   ss=tuple(r['selected'] or ());scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],propose(p,s,pre,ss,mode)['sha'],s.next_tick,4,'observed_current'))
   s=replay(rr,pre,ss,scope,chosen['prepared'] if chosen and chosen['execution_kind']=='joint' else None,bool(chosen and chosen['execution_kind']=='stock'))
   totals['committed']+=1;totals['selected_exact']+=1
  units=rr['actual_tonic_units'];assert type(units) is int and 0<=units<=shared.remaining;spent+=units;totals['positive_tonic_commits']+=int(units>0)
  for z,j in enumerate(rr['receipt']['decision']['batches']):
   if j is None or not rr['receipt']['qualified'][z]:continue
   ba=p.batches[z][j];zones.add(z)
   for pos,k in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];seen[z,pos]=True;values[z,pos]=rr['receipt']['readback'][z][k]/p.scale
 assert s.index==v['route_ticks']==len(v['records']) and sum(totals[k] for k in ('shadow','stock_probe','active_preview'))==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent'] and list(s.cursor)==v['cursor'] and spent==v['tonic_spent_units']
 assert {k:totals[k] for k in ('shadow','stock_probe','active_preview','committed')}==v['counts']
 if v['terminal'] is not None:assert eq(pending(p,s),v['terminal']) and v['terminal']['terminal']
 else:assert s.status==v['status']
 err=float(np.max(abs(values-x)));qualified=bool(s.status=='support_complete' and np.array_equal(seen,x>0) and err<=1e-4);f=v['field']
 assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
 if qualified:assert inverse_numeric(q,m,g,values,seen)['status']=='detached_numeric_only'
 return dict(committed=s.index,speculative=v['preview_ticks'],counts=totals,field=f['status'],max_error=err,observed=f['observed'],required=f['required'],evidence_zones=sorted(zones),mass=v['spent'],tonic_units=spent,baseline=v['baseline'])

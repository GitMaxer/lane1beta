"""Y584 independent actual branch/local/resource and exhaustive policy audit."""
import json,sys,hashlib,math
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

from .resources import verify_state,verify_transition
from .arbitration import proof_candidate,arbitrate,dominance

def raw(r):
 return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','stock_rows','joint_local_group','actual_tonic_units','stage_sha','resource')}

def joint_audit(doc,q,m,g,cs,p,mode,v,policy):
 assert v['h_unchanged'] and v['start']==doc['rest_clock'] and v['policy']==policy;s=start(p,v['start'][0]);x=bind(q,m,g);seen=np.zeros(x.shape,bool);values=np.zeros_like(x)
 totals=dict(shadow=0,stock_probe=0,active_preview=0,committed=0,stock_locals=0,actual_local_checks=0,branch_inverse=0,selected_exact=0,groups=0,positive_tonic_commits=0,conditional_refusals=0,active_refusals=0,stock_refusals=0)
 spent=0;zones=set();prior_resource=doc['rest_resource'];opportunities=ties=dominators=chosen_changes=0;observed_load=[];observed_ca=[];legacy_probes=legacy_active=0
 def replay(rr,pre,ss,scope,prepared=None,probe=False):
  d=propose(p,s,tuple(pre),tuple(ss),mode);r=rr['receipt'];assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,p.active_cap);sp=unpack(f['spikes'])
  assert eq(scope,asdict(Scope(scope['owner_sha'],scope['root_sha'],d['sha'],d['tick'],4,'observed_current')))
  assert verify_transition(rr['resource'],pre_resource,scope,f)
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
  pre=safety(r['pre_chemistry']);pre_resource=r['pre_resource'];assert verify_state(pre_resource) and eq(pre_resource,prior_resource) and r['policy']==policy and list(pre)==r['safe'] and r['pre_chemistry']['tick']==s.next_tick-1==pre_resource['tick'] and r['pre_chemistry']['atp']==pre_resource['atp'] and r['pre_chemistry']['ado']==pre_resource['ado'] and r['pre_chemistry']['global_ado']==pre_resource['global_ado']
  clock=[s.next_tick-1]*2;shared=SharedLimits(doc['tick_units'],doc['cumulative_units'],spent,'local');assert eq(asdict(shared),r['shared'])
  assert r['group_verified']==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True,resource_sha=pre_resource['sha']);totals['groups']+=1
  def check(c,ss,phase,prepared=None,probe=False):
   assert c['restored']==dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=clock,same_life=True,resource_sha=pre_resource['sha']) and c['physical_authority'] is False
   scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],propose(p,s,pre,ss,mode)['sha'],s.next_tick,4,'observed_current'));assert eq(scope,c['scope'])
   replay(c['raw'],pre,ss,scope,prepared,probe);assert digest(c['raw'])==c['sha'];totals[phase]+=1
  sh=r['shadow'];check(sh,(),'shadow');assert sh['raw']['actual_tonic_units']==0 and not any(sh['raw']['receipt']['qualified'])
  active=tuple(sh['raw']['receipt']['frame']['active']);spec=[z for z in choices(p,s,pre) if set(z['subset'])<=set(active)];cand={tuple(c['subset']):c for c in r['candidates']}
  def eval_c(z):
   c=cand[z['subset']];stock=c['stock_probe'];check(stock,z['subset'],'stock_probe',probe=True);assert tuple(stock['raw']['receipt']['frame']['active'])==active
   prepared=prepare(Scope(**stock['scope']),stock['raw']['stock_rows'],z['subset'],tuple(LocalLimits() for _ in range(4)),shared)
   assert eq(prepared,c['prepared']) and verify_prepared(c['prepared'])
   if prepared['status']!='prepared_full_conditional':
    assert c['execution_kind'] is None and c['active_preview'] is None and c['status']=='refused' and eq(c['raw'],stock['raw']);totals['conditional_refusals']+=1;assert eq(proof_candidate(p,s,z,c,pre_resource,active,r['pre_sha'],r['snapshot_sha'],pre,mode),c['proof']);return c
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
   assert eq(proof_candidate(p,s,z,c,pre_resource,active,r['pre_sha'],r['snapshot_sha'],pre,mode),c['proof']);return c
  assert set(cand)=={tuple(z['subset']) for z in spec} and len(cand)==len(r['candidates']),'exhaustive current candidate coverage'
  for z in sorted(spec,key=lambda v:(-len(v['subset']),F(*v['mass']),tuple(v['subset']))):eval_c(z)
  arb=arbitrate(spec,[c['proof'] for c in r['candidates']],pre_resource,owner_sha=r['pre_sha'],root_sha=r['snapshot_sha'],plan_sha=p.identity,source_pin=p.source_pin,h_sha=p.h_sha,safe=pre,active=active);assert eq(arb,r['arbitration'])
  baseline,lazy=exact_lazy(spec,lambda z:cand[tuple(z['subset'])]);assert eq(lazy,r['hypothetical_legacy_lazy']) and eq(baseline['subset'] if baseline else None,arb['baseline'])
  selected=arb['baseline'] if policy=='baseline_lex' else arb['resource'];assert eq(selected,r['selected']);chosen=cand[tuple(selected)] if selected is not None else None
  assert r['group_scope']==dict(native_snapshot_contract='integrated.native_tick_snapshot.v2',no_external_callback=True,quiescent_credit=True,root_per_candidate_count=1+len(cand)+sum(c['active_preview'] is not None for c in cand.values()),full_per_candidate_count=0,intermediate_full_scope='not_fully_observed',full_group_boundary=True,physical_authority=False)
  opportunities+=int(arb['changed']);ties+=arb['exact_dose_ties'];dominators+=arb['dominators'];chosen_changes+=int(policy=='resource_pareto' and arb['changed']);legacy_probes+=len(lazy['tested']);legacy_active+=sum(cand[tuple(ss)]['active_preview'] is not None for ss in lazy['tested'])
  rr=raw(r);sel=chosen or sh;assert digest(rr)==sel['sha'] and tuple(rr['receipt']['frame']['active'])==active
  prior_resource=rr['resource']['post'];observed_load.append(prior_resource['previous_load']);observed_ca.append(prior_resource['previous_ca_by_zone'])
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
 assert (opportunities,ties,dominators)==(v['resource_opportunities'],v['exact_dose_ties'],v['dominator_count'])
 return dict(committed=s.index,speculative=v['preview_ticks'],counts=totals,field=f['status'],max_error=err,observed=f['observed'],required=f['required'],evidence_zones=sorted(zones),mass=v['spent'],tonic_units=spent,baseline=v['baseline'],wall=v['wall'],resource_opportunities=opportunities,exact_dose_ties=ties,dominators=dominators,actual_resource_selection_changes=chosen_changes,hypothetical_legacy_preview_count=s.index+legacy_probes+legacy_active,model_proxy_previous_load_sum=[math.fsum(x[z] for x in observed_load) for z in range(4)],model_previous_ca_sum=[math.fsum(x[z] for x in observed_ca) for z in range(4)],end_atp=prior_resource['atp'],end_ado=prior_resource['ado'],end_global_ado=prior_resource['global_ado'],energy_authority=False)

def common_prefix(a,b):
 """Independent matched same-owner trajectory until first selection divergence."""
 count=0;first=None
 for i,(r,t) in enumerate(zip(a['records'],b['records'])):
  assert r['pre_sha']==t['pre_sha'] and r['pre_rng']==t['pre_rng'] and r['snapshot_sha']==t['snapshot_sha'] and eq(r['pre_resource'],t['pre_resource']),'common-prefix same current root/RNG/resource'
  assert eq(r['shadow'],t['shadow']) and eq(r['candidates'],t['candidates']) and eq(r['arbitration'],t['arbitration']),'both policies identical exhaustive current evidence at common prefix'
  if r['selected']!=t['selected']:
   ar=r['arbitration'];assert ar['changed'] and eq(r['selected'],ar['baseline']) and eq(t['selected'],ar['resource'])
   q={tuple(c['subset']):c['proof'] for c in r['candidates']};x=q[tuple(r['selected'])];y=q[tuple(t['selected'])]
   assert x['cost_branch']==y['cost_branch'] and x['cost_tonic']==y['cost_tonic'] and x['qualified_count']==y['qualified_count'] and y['facets']>=x['facets'] and y['coordinates']>=x['coordinates'] and dominance(y['post'],x['post'])==(True,True)
   first=dict(tick=r['receipt']['frame']['tick'],index=i,baseline_subset=r['selected'],resource_subset=t['selected'],same_mass=x['cost_branch'],same_tonic=x['cost_tonic'],baseline_facets=x['facets'],resource_facets=y['facets'],baseline_coords=x['coordinates'],resource_coords=y['coordinates'],baseline_atp=x['post']['atp'],resource_atp=y['post']['atp'],baseline_ado=x['post']['ado'],resource_ado=y['post']['ado'],baseline_previous_load=x['post']['previous_load'],resource_previous_load=y['post']['previous_load'],baseline_previous_ca=x['post']['previous_ca_by_zone'],resource_previous_ca=y['post']['previous_ca_by_zone'],physical_proxy_only=True)
   break
  assert eq(raw(r),raw(t)),'same chosen actual native raw parity across common prefix';count+=1
 if first is None:assert len(a['records'])==len(b['records'])==count and a['chain']==b['chain'] and a['status']==b['status'],'identical complete trajectory when no selection divergence'
 return dict(common_actual_ticks=count,first_selection_divergence=first,identical_trajectory=first is None,same_dose_whole_policy=a['spent']==b['spent'] and a['tonic_spent_units']==b['tonic_spent_units'],same_elapsed=a['route_ticks']==b['route_ticks'],energy_authority=False)
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in (28501,28503,28507) and doc['tick_units']==768 and doc['cumulative_units']==6144
 out=dict(seed=doc['seed'],status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),committed=doc['physical_ticks'],speculative=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=doc['warmup_ticks'],extra_prep_ticks=doc['extra_prep_ticks'],error=doc.get('error'),physical_authority=False,energy_authority=False)
 if doc['status']=='failed':
  out['failed_arm']=doc.get('failed_arm');out['scope']='engineering failure retained; no completed policy comparison authority';return out
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 assert tuple(doc['capacities'])==caps and doc['top_k']==2 and doc['training_ticks']==20 and len(doc['warmup'])==8 and doc['warmup_ticks']==8 and doc['extra_prep_ticks']==32 and len(doc['extra_prep'])==32
 assert [f['tick'] for f in doc['extra_prep']]==list(range(doc['warmup'][-1]['tick']+1,doc['warmup'][-1]['tick']+33)) and doc['rest_clock']==[doc['extra_prep'][-1]['tick']]*2 and doc['prep_before_weight']==doc['prep_after_weight']==doc['frozen_weight_sha'] and verify_state(doc['rest_resource'])
 a=doc['source'];name='held-1';q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert a['source']==name and a['source_pin']==q.packet.source_pin and a['h_sha']==q.packet.h_sha and q.width==512
 if a['status']=='geometry_refused':
  try:g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);build(q,m,g,tt)
  except ValueError:pass
  else:raise ValueError('unreproduced geometry refusal')
  assert doc['physical_ticks']==60 and doc['preview_ticks']==0;out['geometry_refused']=True;return out
 g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt);assert eq(asdict(g),a['g']) and eq(asdict(p),a['plan']) and eq([asdict(c) if c else None for c in cs],a['codecs'])
 out.update(source=name,h_sha=q.packet.h_sha,g_sha=g.identity,arms={});tc=60;ts=0
 for policy in ('baseline_lex','resource_pareto'):
  v=a['arms'][policy];u=joint_audit(doc,q,m,g,cs,p,'correct',v,policy);out['arms'][policy]=u;tc+=u['committed'];ts+=u['speculative']
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'] and len({u['baseline'] for u in out['arms'].values()})==1
 out['matched_prefix']=common_prefix(a['arms']['baseline_lex'],a['arms']['resource_pareto'])
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))

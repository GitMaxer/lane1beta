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

from experiments.knowledge_core_unification.yellow.y574.edge import action_sha,select,paired,TOTAL_CAP
from experiments.knowledge_core_unification.yellow.y574.audit_edge import audit_edge

from experiments.knowledge_core_unification.yellow.y578.lazy import select as lazy_select,ident

def raw(r):
 return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','stock_rows','joint_local_group','actual_tonic_units','stage_sha','edge')}

def joint_audit(doc,q,m,g,cs,p,mode,v):
 assert v['h_unchanged'] and v['start']==doc['rest_clock'];s=start(p,v['start'][0]);x=bind(q,m,g);seen=np.zeros(x.shape,bool);values=np.zeros_like(x)
 totals=dict(shadow=0,stock_probe=0,active_preview=0,committed=0,stock_locals=0,actual_local_checks=0,branch_inverse=0,selected_exact=0,groups=0,positive_tonic_commits=0,conditional_refusals=0,active_refusals=0,stock_refusals=0)
 spent=0;edge_spent=F(0);zones=set();prev=doc['extra_prep'][-1];cc={tuple(c['edge']):c for c in doc['connectors']};prune_stats=[]
 def replay(rr,pre,ss,scope,prepared=None,probe=False,action=None):
  d=propose(p,s,tuple(pre),tuple(ss),mode);r=rr['receipt'];assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,p.active_cap);sp=unpack(f['spikes'])
  assert eq(scope,asdict(Scope(scope['owner_sha'],scope['root_sha'],action_sha(d,action),d['tick'],4,'observed_current')))
  audit_edge(rr['edge'],f,prev,cc,doc['connector_weight'],action)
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
  def check(c,ss,phase,prepared=None,probe=False,action=None):
   assert c['restored']==dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=clock,same_life=True) and c['physical_authority'] is False
   scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],action_sha(propose(p,s,pre,ss,mode),action),s.next_tick,4,'observed_current'));assert eq(scope,c['scope'])
   replay(c['raw'],pre,ss,scope,prepared,probe,action);assert digest(c['raw'])==c['sha'];totals[phase]+=1
  sh=r['shadow'];check(sh,(),'shadow');assert sh['raw']['actual_tonic_units']==0 and not any(sh['raw']['receipt']['qualified'])
  active=tuple(sh['raw']['receipt']['frame']['active']);spec=[z for z in choices(p,s,pre) if set(z['subset'])<=set(active)];cand={(tuple(c['subset']),c['edge_action']['sha'] if c['edge_action'] else None):c for c in r['candidates']}
  candidate_specs=[];cmap={};assert F(*r['edge_spent_before'])==edge_spent
  for z in spec:
   ss=z['subset'];action=select(sh['raw']['edge'],ss,TOTAL_CAP-edge_spent) if v['allow_boost'] else None
   candidate_specs.append(dict(subset=ss,mass=z['mass'],edge=(),edge_cost=(0,1),action=None))
   if action is not None:candidate_specs.append(dict(subset=ss,mass=z['mass'],edge=action['edge'],edge_cost=action['cost'],action=action))
  def outcome(z,c,a,kind):
   ar=a['raw'];rec=ar['receipt'];assert tuple(rec['frame']['active'])==active and eq(ar,c['raw']) and a['sha']==c['sha'] and c['execution_kind']==kind
   local_ok=ar['joint_local_group']['verified'] if kind=='joint' else True
   ok=bool(local_ok and all(rec['qualified'][k] for k in z['subset']) and ar['actual_tonic_units']==c['prepared']['joint']['selected_units'])
   assert c['status']==('qualified' if ok else 'refused')
   mass=sum((unpair(k['mass']) for k in rec['deliveries'] if k is not None),F(0));assert mass==unpair(c['cost_branch']) and ar['actual_tonic_units']==c['cost_tonic']
   if not ok:totals['active_refusals' if kind=='joint' else 'stock_refusals']+=1
   return dict(subset=z['subset'],edge=z['edge'],edge_cost=z['edge_cost'],status=c['status'],cost_branch=c['cost_branch'],cost_tonic=c['cost_tonic'],raw_sha=c['sha'])
  def stock_probe(z):
   action=z['action'];c=cand.pop((tuple(z['subset']),action['sha'] if action else None));cmap[ident(z)]=c;assert eq(c['edge_action'],action)
   stock=c['stock_probe'];check(stock,z['subset'],'stock_probe',probe=True,action=action);assert tuple(stock['raw']['receipt']['frame']['active'])==active
   prepared=prepare(Scope(**stock['scope']),stock['raw']['stock_rows'],z['subset'],tuple(LocalLimits() for _ in range(4)),shared)
   assert eq(prepared,c['prepared']) and verify_prepared(c['prepared'])
   if prepared['status']!='prepared_full_conditional':
    assert c['execution_kind'] is None and c['active_preview'] is None and c['status']=='refused' and eq(c['raw'],stock['raw']);totals['conditional_refusals']+=1;return dict(status=prepared['status'])
   n=prepared['joint']['selected_units']
   if n==0:
    assert c['active_preview'] is None
    return dict(status=prepared['status'],minimum_units=0,zero_result=outcome(z,c,stock,'stock'))
   return dict(status=prepared['status'],minimum_units=n,zero_result=None)
  def active_probe(z,pr):
   c=cmap[ident(z)];prepared=c['prepared'];assert pr['minimum_units']==prepared['joint']['selected_units'] and c['active_preview'] is not None
   a=c['active_preview'];check(a,z['subset'],'active_preview',prepared=prepared,action=z['action'])
   return outcome(z,c,a,'joint')
  win,proof=lazy_select(candidate_specs,stock_probe,active_probe);chosen=cmap[ident(win)] if win else None
  assert eq(proof,r['lazy']) and eq(chosen['subset'] if chosen else None,r['selected']) and not cand
  for z in proof:
   if z['status']=='skip_active_after_stock':
    c=cmap[ident(dict(subset=z['id'][0],edge=z['id'][1]))]
    assert c['status']=='pruned_active' and c['active_preview'] is None and c['execution_kind'] is None and eq(c['raw'],c['stock_probe']['raw'])
  action=chosen['edge_action'] if chosen else None;assert eq(action,r['selected_edge']);prune_stats.extend(proof)
  rr=raw(r);sel=chosen or sh;assert digest(rr)==sel['sha'] and tuple(rr['receipt']['frame']['active'])==active
  ss=tuple(r['selected'] or ());scope=asdict(Scope(r['pre_sha'],r['snapshot_sha'],action_sha(propose(p,s,pre,ss,mode),action),s.next_tick,4,'observed_current'))
  s=replay(rr,pre,ss,scope,chosen['prepared'] if chosen and chosen['execution_kind']=='joint' else None,bool(chosen and chosen['execution_kind']=='stock'),action);prev=rr['receipt']['frame'];edge_spent+=F(*rr['edge']['cost']);assert edge_spent<=TOTAL_CAP
  totals['committed']+=1;totals['selected_exact']+=1
  units=rr['actual_tonic_units'];assert type(units) is int and 0<=units<=shared.remaining;spent+=units;totals['positive_tonic_commits']+=int(units>0)
  for z,j in enumerate(rr['receipt']['decision']['batches']):
   if j is None or not rr['receipt']['qualified'][z]:continue
   ba=p.batches[z][j];zones.add(z)
   for pos,k in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];seen[z,pos]=True;values[z,pos]=rr['receipt']['readback'][z][k]/p.scale
 assert s.index==v['route_ticks']==len(v['records']) and sum(totals[k] for k in ('shadow','stock_probe','active_preview'))==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent'] and list(s.cursor)==v['cursor'] and spent==v['tonic_spent_units'] and edge_spent==F(*v['edge_spent'])
 assert {k:totals[k] for k in ('shadow','stock_probe','active_preview','committed')}==v['counts']
 if v['terminal'] is not None:assert eq(pending(p,s),v['terminal']) and v['terminal']['terminal']
 else:assert s.status==v['status']
 err=float(np.max(abs(values-x)));numeric_ok=bool(s.status=='support_complete' and np.array_equal(seen,x>0) and err<=1e-4);qualified=bool(numeric_ok and mode=='correct');f=v['field'];assert f['diagnostic_numeric_match']==numeric_ok and f['physical_factual_custody']==qualified
 assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
 if qualified:assert inverse_numeric(q,m,g,values,seen)['status']=='detached_numeric_only'
 return dict(committed=s.index,speculative=v['preview_ticks'],counts=totals,field=f['status'],diagnostic_numeric_match=numeric_ok,max_error=err,observed=f['observed'],required=f['required'],evidence_zones=sorted(zones),mass=v['spent'],tonic_units=spent,edge_spent=pair(edge_spent),pruning=prune_stats,baseline=v['baseline'])

def comparator_physical(pre):
 if pre is None:return None
 return {k:v for k,v in pre.items() if k not in ('scope','sha')}
def physical(r):
 out={k:r[k] for k in ('receipt','branch_rows','measured_branch','actual_tonic_units','edge')}
 loc=[]
 for l in r['local_rows']:
  if l is None:loc.append(None);continue
  # Scope/derived receipt seals may include ephemeral process root/owner;
  # retain every actual input, comparator, state, charge and outcome.
  q={k:v for k,v in l.items() if k not in ('pre','approval','after')};q['pre']=comparator_physical(l['pre'])
  for k in ('approval','after'):
   a=l[k]
   q[k]=None if a is None else {p:v for p,v in a.items() if p not in ('stage_sha','approval_sha','current_sha','sha')}
  loc.append(q)
 out['local_rows']=loc
 stock=[]
 for x in r['stock_rows']:
  stock.append(None if x is None else {**{k:v for k,v in x.items() if k not in ('pre','sha')},'pre':comparator_physical(x['pre'])})
 out['stock_rows']=stock
 group=r['joint_local_group'];out['joint_local_group']=None if group is None else {k:v for k,v in group.items() if k not in ('stage_sha','sha')}
 return out
def compare(v,old):
 for k in ('start','mode','status','terminal','route_ticks','spent','tonic_spent_units','edge_spent','cursor','chain','h_unchanged','field','allow_boost'):assert eq(v[k],old[k]),k
 raw_exact=0;physical_exact=0
 for a,b in zip(v['records'],old['records'],strict=True):
  assert eq(a['selected'],b['selected']) and eq(a['selected_edge'],b['selected_edge']) and eq(a['pre_chemistry'],b['pre_chemistry'])
  assert eq(physical(a),physical(b)),'actual selected physical path mismatch';physical_exact+=1
  raw_exact+=int(eq(raw(a),raw(b)))
 return dict(actual_selected_physical_exact=physical_exact,complete_raw_with_owner_scope_exact=raw_exact,old_committed=old['route_ticks'],new_committed=v['route_ticks'],old_speculative=old['preview_ticks'],new_speculative=v['preview_ticks'],old_wall=old['wall'],new_wall=v['wall'])
def audit(path,prior_path):
 b=path.read_bytes();doc=json.loads(b);prior=json.loads(prior_path.read_bytes());assert doc['seed']==prior['seed'] and prior['status']=='complete';assert doc['status']=='complete' and doc['seed'] in (28451,28453,28457) and doc['tick_units']==768 and doc['cumulative_units']==6144 and doc['include_sham']
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 for k in ('training_ticks','warmup','extra_prep','prep_before_weight','prep_after_weight','capacities','frozen_weight_sha','rest_clock','rest_rng','connector_weight','connectors','trees'):assert eq(doc[k],prior[k]),k
 assert tuple(doc['capacities'])==caps and doc['top_k']==2 and doc['training_ticks']>=0 and len(doc['warmup'])==8 and len(doc['extra_prep'])==32
 out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),training_ticks=doc['training_ticks'],warmup_ticks=8,capacities=caps,sources=[]);tc=doc['training_ticks']+40;ts=0
 for a,name in zip(doc['sources'],sorted(w.states)[1:2],strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert a['source']==name and a['source_pin']==q.packet.source_pin and a['h_sha']==q.packet.h_sha and q.width==512
  if a['status']=='geometry_refused':
   try:g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);build(q,m,g,tt)
   except ValueError:pass
   else:raise ValueError('unreproduced geometry refusal')
   out['sources'].append(dict(source=name,status=a['status']));continue
  g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt);assert eq(asdict(g),a['g']) and eq(asdict(p),a['plan']) and eq([asdict(c) if c else None for c in cs],a['codecs'])
  orig=next(t for t in prior['sources'] if t['source']==name);assert eq(a['plan'],orig['plan']) and eq(a['g'],orig['g'])
  o=dict(source=name,h_sha=q.packet.h_sha,g_sha=g.identity,arms={});out['sources'].append(o)
  for label,mode,boost in [('joint_stock','correct',False),('joint_adaptive','correct',True),('joint_sham','sham',True)]:
   v=a['arms'][label];assert v['allow_boost']==boost;u=joint_audit(doc,q,m,g,cs,p,mode,v);o['arms'][label]=u;tc+=u['committed'];ts+=u['speculative']
   old=orig['arms'][label];u['comparison']=compare(v,old)
  assert len({k['baseline'] for k in o['arms'].values()})==1
  u,v=o['arms']['joint_adaptive'],o['arms']['joint_sham'];o['joint_sham_matched']=dict(same_start=u['baseline']==v['baseline'],same_mass=F(*u['mass'])==F(*v['mass']),same_window=u['committed']==v['committed'],same_tonic=u['tonic_units']==v['tonic_units'],same_edge=F(*u['edge_spent'])==F(*v['edge_spent']))
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))

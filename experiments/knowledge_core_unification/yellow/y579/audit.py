"""Independent actual four-zone combined controlled-block + staged joint audit.
Uses prior exact tree and current local replay, not reconstructed owner tensor
hashes. Sham is separately diagnostic, never factual custody.
"""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from collections import Counter
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,events
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y560.audit import audit_arm
from experiments.knowledge_core_unification.yellow.y561.audit import joint_audit,raw
from experiments.knowledge_core_unification.yellow.y577.causal_audit import compare
SEEDS=(28471,28473,28477)

def check_chem(initial,pert):
 assert safety(initial)==(True,)*4 and safety(pert)==(False,True,True,True)
 assert pert['atp'][0]==.20 and pert['ado'][0]==.80
 assert [pert[k][1:] for k in ('atp','ado')]==[initial[k][1:] for k in ('atp','ado')]
 assert all(pert[k]==initial[k] for k in ('tick','global_ado','phase'))
 return True

def causal(v):
 co=Counter({k:0 for k in ('groups','candidate_pairs','selected_active','zone_comparisons','matched','unmatched','local_verified','positive_units','stock_zero_to_spike','stock_zero_to_own_mesh','stock_unqualified_to_branch','selected_zero_to_branch','selected_zero_spike_to_mesh_and_branch','selected_units')});details=[]
 for row in v['records']:
  co['groups']+=1
  for c in row['candidates']:
   if c['active_preview'] is None:continue
   co['candidate_pairs']+=1
   sel=(row['selected'] is not None and tuple(row['selected'])==tuple(c['subset']) and c['status']=='qualified')
   if sel:
    assert digest(raw(row))==c['sha'];co['selected_active']+=1;co['selected_units']+=row['actual_tonic_units']
   for z in compare(c,row):
    co['zone_comparisons']+=1
    if not z['matched']:co['unmatched']+=1;continue
    co['matched']+=1;co['local_verified']+=int(z['local_verified']);co['positive_units']+=int(z['units']>0)
    zero=z['stock_spikes']==0 and z['active_spikes']>0 and z['units']>0 and z['local_verified'];ev=zero and z['active_own_mesh'] and not z['stock_own_mesh'];branch=z['active_branch_qualified'] and not z['stock_branch_qualified'] and z['units']>0 and z['local_verified']
    co['stock_zero_to_spike']+=int(zero);co['stock_zero_to_own_mesh']+=int(ev);co['stock_unqualified_to_branch']+=int(branch)
    if sel:
     co['selected_zero_to_branch']+=int(branch);co['selected_zero_spike_to_mesh_and_branch']+=int(ev and branch)
     details.append(dict(tick=row['receipt']['frame']['tick'],matched=True,**{k:x for k,x in z.items() if k!='matched'}))
 assert co['selected_units']==v['tonic_spent_units']
 return dict(counts=dict(co),selected_matched=details)

def match(u,v):return dict(same_start=u['baseline']==v['baseline'],same_mass=F(*u['mass'])==F(*v['mass']),same_window=u['committed']==v['committed'],same_tonic=u.get('tonic_units',0)==v.get('tonic_units',0))

def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in SEEDS
 if doc['status']!='complete':return dict(seed=doc['seed'],status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),physical_ticks_recorded=doc['physical_ticks'],speculative_ticks_recorded=doc['preview_ticks'],error=doc.get('error'),physical_authority=False,scope='failed archive only, not qualified')
 assert doc['tick_units']==768 and doc['cumulative_units']==6144 and doc['training_ticks']==20 and len(doc['warmup'])==8
 assert doc['extra_prep_ticks']==32 and len(doc['extra_prep'])==32 and [f['tick'] for f in doc['extra_prep']]==list(range(doc['warmup'][-1]['tick']+1,doc['warmup'][-1]['tick']+33)) and doc['rest_clock']==[doc['extra_prep'][-1]['tick']]*2
 prep_own=[sum(events(f,f['tick'],4,2)) for f in doc['extra_prep']]
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 assert tuple(doc['capacities'])==caps and doc['top_k']==2 and doc['frozen_weight_sha']==doc['prep_after_weight']
 out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),training_ticks=20,warmup_ticks=8,extra_prep_ticks=32,prep_own_events=prep_own,prep_weight_equal=doc['prep_before_weight']==doc['prep_after_weight'],capacities=caps,sources=[]);tc=60;ts=0
 for a,name in zip(doc['sources'],sorted(w.states)[1:2],strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert a['source']==name and a['source_pin']==q.packet.source_pin and a['h_sha']==q.packet.h_sha and q.width==512
  initial,pert=a['initial_chemistry'],a['perturbed_chemistry'];assert check_chem(initial,pert) and a['perturbed_sha']!=doc['rest_sha']
  assert initial['tick']==doc['rest_clock'][0] and pert['tick']==doc['rest_clock'][0]
  g0=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cs0,p0=build(q,m,g0,tt);g1=choose(q.packet.h()>0,caps,safety(pert),active_cap=2);cs1,p1=build(q,m,g1,tt)
  for label,g,cs,p in [('base',g0,cs0,p0),('remap',g1,cs1,p1)]:assert eq(asdict(g),a[label+'_geometry']) and eq(asdict(p),a[label+'_plan']) and eq([asdict(c) if c else None for c in cs],a[label+'_codecs'])
  assert g1.demand[0]==0
  o=dict(source=name,h_sha=q.packet.h_sha,old_geometry=g0.identity,new_geometry=g1.identity,old_demand=g0.demand,new_demand=g1.demand,geometry_changed=g0.identity!=g1.identity,arms={});out['sources'].append(o)
  labels=('unperturbed','frozen_map','remap','joint_remap','joint_remap_sham');assert set(a['arms'])==set(labels)
  for label in labels:
   v=a['arms'][label];base=label in ('unperturbed','frozen_map');gg,cs,p=(g0,cs0,p0) if base else (g1,cs1,p1);active=label.startswith('joint');mode='sham' if label.endswith('sham') else 'correct';assert v['mode']==mode
   # evaluation_context read-only flags change the serialized internal root.
   # Compare internal baselines and first pre-call pins, not outside flags.
   assert v['baseline']==v['records'][0]['pre_sha'] and v['records'][0]['pre_chemistry']==(initial if label=='unperturbed' else pert)
   u=joint_audit(doc,q,m,gg,cs,p,mode,v) if active else audit_arm(doc,q,m,gg,cs,p,mode,v);tc+=u['committed'];ts+=u['speculative']
   u.update(unsafe_zone0_pre_ticks=sum(not row['safe'][0] for row in v['records']),zone0_current_refusals=sum(row['branch_rows'][0] is not None and bool(row['branch_rows'][0].get('refused_current_chemistry')) for row in v['records']),last_zone0_pre_chemistry={k:v['records'][-1]['pre_chemistry'][k][0] for k in ('atp','ado')},physical_factual_custody=mode=='correct' and u['field']=='qualified_support_assisted')
   if active:u['causal']=causal(v)
   else:u['tonic_units']=0
   o['arms'][label]=u
  assert len({a['arms'][l]['records'][0]['snapshot_sha'] for l in labels[1:]})==1
  assert len({a['arms'][l]['baseline'] for l in labels[1:]})==1 and a['arms']['unperturbed']['baseline']!=a['arms']['joint_remap']['baseline']
  assert len({a['arms'][l]['records'][0]['pre_sha'] for l in labels[1:]})==1 and all(a['arms'][l]['records'][0]['pre_rng']==doc['rest_rng'] for l in labels)
  o['matched_challenge_root']=True;o['remap_joint_matched']=match(o['arms']['remap'],o['arms']['joint_remap']);o['joint_sham_matched']=match(o['arms']['joint_remap'],o['arms']['joint_remap_sham'])
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))

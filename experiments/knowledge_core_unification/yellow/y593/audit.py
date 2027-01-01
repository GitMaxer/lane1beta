"""Independent actual one-current paired branch/local/resource/provenance replay."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y503.audit import inverse
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,before_apply,after_apply,stock_receipt,actual_local_group,verify_prepared
from experiments.knowledge_core_unification.yellow.y584.resources import verify_transition
from experiments.knowledge_core_unification.yellow.y584.arbitration import proof_candidate
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,need,body
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified,append_current
from .lock import build_lock,select_candidate,SEED,TICK
from .compare import archive_original_exact,shadow_exact,append_no_dose,compare_qualified

def replay(rr,plan,s,cs,trees,scope,pre_resource,prepared=None,probe=False):
 r=rr['receipt'];ss=tuple(r['decision']['subset']);pre=safety(pre_resource);d=propose(plan,s,pre,ss,'correct');assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,plan.active_cap);sp=unpack(f['spikes'])
 assert eq(scope,asdict(Scope(scope['owner_sha'],scope['root_sha'],d['sha'],d['tick'],4,'observed_current'))) and verify_transition(rr['resource'],pre_resource,scope,f)
 assert set(f['active'])=={z for z,l in enumerate(rr['local_rows']) if l is not None}
 rows=[None]*4;after=[None]*4;charge=F(0);inv=0;locals_checked=0
 for z in range(4):
  l=rr['local_rows'][z];br=rr['branch_rows'][z];de=r['deliveries'][z];measured=rr['measured_branch'][z]
  if br is not None:
   assert br['tick']==[s.next_tick]*2 and br['chemistry']['tick']==s.next_tick and br['tree_sha']==cs[z].tree_sha
   if br.get('refused_current_chemistry'):assert de is None and np.any(unpack(d['targets'][z])>0) and not safety(br['chemistry'])[z]
   else:assert de is not None and np.array_equal(unpack(br['raw_input']),unpack(de['base']))
  if de is not None and np.any(unpack(de['realized'])>0):
   assert br is not None and safety(br['chemistry'])[z] and l is not None
   try:iv=inverse(trees[z],br)[list(cs[z].actual_branches)]
   except ValueError:assert measured is None and 'readback_refusal' in br
   else:assert measured is not None and np.max(np.abs(iv-np.asarray(measured)))<=1e-12;inv+=1
  else:assert measured is None
  if l is None:continue
  assert l['tick']==[s.next_tick]*2 and l['chemistry']['tick']==s.next_tick and np.array_equal(unpack(l['native_s']),sp[z]) and np.all(unpack(l['stock_tonic'])==1.5)
  u=unpack(l['actual_tonic']).reshape(-1);actual=unpack(l['native_s']).reshape(-1)>0;gap=(unpack(l['native_v_s_pre_reset']).astype('f4')-unpack(l['native_theta_eff']).astype('f4')).reshape(-1)
  charge+=sum(((F(float(w))-F(1.5))*256 for w in u),F(0));positive=bool(z in ss and de is not None and de['status']=='exact' and np.any(unpack(de['realized'])>0));assert l['positive_branch_witness']==positive
  if l['pre'] is not None:
   pr=l['pre'];assert positive and eq(pr['scope'],scope) and eq(pr['chem'],l['chemistry']) and pr['zone']==z
  if probe and l['pre'] is not None:rows[z]=stock_receipt(l['pre'],u,actual,gap,positive_branch_witness=positive)
  if prepared is not None and z in ss:
   approval=before_apply(prepared,Scope(**scope),z,l['pre']);assert eq(approval,l['approval'])
   if approval['status']=='conditional_tonic_for_current_native_preview':after[z]=after_apply(prepared,approval,u,actual,gap);assert eq(after[z],l['after']);locals_checked+=1
   else:assert np.all(u==1.5) and l['after'] is None
  else:assert np.all(u==1.5) and l['approval'] is None and l['after'] is None
 assert eq(rows,rr['stock_rows'])
 group=actual_local_group(prepared,after) if prepared is not None else None;assert eq(group,rr['joint_local_group']) and rr['stage_sha']==(prepared['sha'] if prepared else None)
 units=int(charge) if charge.denominator==1 else None;assert units==rr['actual_tonic_units']
 for z in range(4):assert eq(r['readback'][z],rr['measured_branch'][z] if ev[z] and (group is None or group['verified']) else None)
 ns,rrr=transition(plan,s,d,r['deliveries'],f,r['readback']);assert eq(rrr,r)
 return ns,inv,locals_checked
def audit(raw_path,archive_path,region_path,lock_path):
 b=raw_path.read_bytes();doc=json.loads(b);lock=json.loads(lock_path.read_text());body(lock)
 need(eq(build_lock(archive_path,region_path),lock) and doc['seed']==SEED,'actual original fixed lock')
 if 'lock_sha' in doc:need(doc['lock_sha']==lock['sha'],'actual attempted lock')
 else:need(doc['status']=='fixed_panel_refusal_or_engineering_failure','preflight lock failure only')
 out=dict(seed=SEED,tick=TICK,status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),lock_sha=lock['sha'],committed=doc['physical_ticks'],speculative=doc['preview_ticks'],prep=doc['training_ticks']+doc['warmup_ticks']+doc['extra_prep_ticks'],error=doc.get('error'),physical_authority=False,energy_authority=False,pure_geometry_authority=False,complete_route_authority=False,arms={})
 if 'current_scope' not in doc:out['scope']='fixed reproduction refused, no paired current authority';return out
 arch=json.loads(archive_path.read_text());row=arch['source']['arms']['baseline_lex']['records'][0];cur=doc['current_scope'];rest=doc['prepared_scope']
 assert doc['training_ticks']==20 and doc['warmup_ticks']==8 and doc['extra_prep_ticks']==32 and eq(doc['warmup'],arch['warmup']) and eq(doc['extra_prep'],arch['extra_prep']) and doc['prep_after_weight']==lock['archive_frozen_weight_sha']
 assert cur['root_sha']==lock['archive_current_root_sha'] and cur['rng']==lock['archive_current_rng'] and cur['clock']==lock['archive_rest_clock'] and eq(cur['resource'],row['pre_resource']) and cur['weight']==lock['archive_frozen_weight_sha'] and rest['rng']==arch['rest_rng'] and eq(rest['resource'],arch['rest_resource'])
 assert doc['archive_rest_full_owner_exact']==(rest['owner_sha']==lock['archive_rest_sha']) and doc['archive_current_full_owner_exact']==(cur['owner_sha']==lock['archive_current_owner_sha'])
 out.update(archive_rest_full_owner_exact=doc['archive_rest_full_owner_exact'],archive_current_full_owner_exact=doc['archive_current_full_owner_exact'],archival_native_root_exact=True)
 w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));tt=[tree(t) for t in arch['trees']];caps=tuple(len(valid(t)) for t in tt);assert doc['actual_tree_pins']==[BranchCodec.pin(t) for t in tt]
 g=choose(q.packet.h()>0,caps,safety(arch['source']['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt);assert p.identity==lock['original_plan_sha'] and g.identity==lock['original_geometry_sha'] and q.packet.h_sha==lock['h_sha'] and q.packet.source_pin==lock['source_pin']
 s=start(p,60);l0=begin(q,m,60,p.budget,p.scale);assert eq(asdict(l0),doc['initial_ledger'])
 safe=tuple(lock['safe']);route=tuple(lock['native_route']);ss=tuple(lock['original_subset']);wi=solve_current(q,m,l0,tt,safe,route,p,s,g.facet_zone,g.facet_offset,cc,ss,cur['owner_sha'],cur['root_sha'],explicit=True);c=select_candidate(wi);alt=_build_verified(q,m,l0,tt,wi,c['sha'])
 assert wi['result']['sha']==lock['region_result_sha'] and c['sha']==lock['candidate_sha'] and alt['plan'].identity==lock['alternate_plan_sha'] and eq(asdict(alt['plan']),doc['alternate_plan'])
 archived=next(z for z in row['candidates'] if list(z['subset'])==lock['original_subset'])
 checked_ticks=0;checked_spec=0
 for label,plan,st,codecs,sel,built in [('original',p,s,cc,ss,None),('alternate',alt['plan'],start(alt['plan'],60),alt['codecs'],tuple(lock['alternate_subset']),alt)]:
  if label not in doc['arms']:continue
  arm=doc['arms'][label]
  if arm['status'] not in ('qualified_current_and_next_no_drive','current_candidate_refused_no_positive_commit'):
   c0=arm.get('counts',{});checked_ticks+=c0.get('committed',0)+c0.get('next_no_drive',0);checked_spec+=sum(c0.get(k,0) for k in ('shadow','stock_probe','active_preview'));out['arms'][label]=dict(status=arm['status'],counts=c0,engineering_partial_unverified=True,error=arm.get('error'),physical_authority=False);continue
  assert eq(arm['actual_pre'],cur) and arm['current_rollback_exact'] and arm['prepared_rest_rollback_exact']
  counts={k:0 for k in ('shadow','stock_probe','active_preview','committed','next_no_drive')};inv=lc=0
  def check(o,phase,prep=None,probe=False):
   nonlocal inv,lc
   sc=o['scope'];assert sc['owner_sha']==cur['owner_sha'] and sc['root_sha']==cur['root_sha'] and sc['tick']==TICK and o['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True) and digest(o['raw'])==o['sha']
   _,i,j=replay(o['raw'],plan,st,codecs,arch['trees'],sc,cur['resource'],prep,probe);inv+=i;lc+=j;counts[phase]+=1
  check(arm['shadow'],'shadow');assert shadow_exact(arm['shadow']['raw'],row['shadow']['raw'])
  if label=='original':assert eq(archive_original_exact(arm['shadow']['raw'],row['shadow']['raw'],doc['archive_current_full_owner_exact']),arm['archive_shadow_reproduction'])
  check(arm['stock_probe'],'stock_probe',probe=True)
  if label=='original':assert eq(archive_original_exact(arm['stock_probe']['raw'],archived['stock_probe']['raw'],doc['archive_current_full_owner_exact']),arm['archive_stock_probe_reproduction'])
  stock=arm['stock_probe'];scope=Scope(**stock['scope']);pr=prepare(scope,stock['raw']['stock_rows'],sel,tuple(LocalLimits() for _ in range(4)),SharedLimits(768,6144,0,'local'));assert eq(pr,arm['prepared']) and verify_prepared(pr)
  cand=arm['candidate'];assert eq(cand['prepared'],pr)
  if pr['status']=='prepared_full_conditional' and pr['joint']['selected_units']>0:check(cand['active_preview'],'active_preview',prep=pr)
  nominal=sum((F(*plan.batches[z][st.cursor[z]].mass) for z in sel),F(0));proof=proof_candidate(plan,st,dict(subset=sel,mass=(nominal.numerator,nominal.denominator)),cand,cur['resource'],route,cur['owner_sha'],cur['root_sha'],safe,'correct');assert eq(proof,arm['proof'])
  summary=dict(status=arm['status'],counts=counts,branch_inverse_checks=inv,actual_local_checks=lc,actual_current_qualified=proof['status']=='qualified')
  if arm['status']=='qualified_current_and_next_no_drive':
   assert proof['status']=='qualified' and digest(arm['committed'])==cand['sha']
   if label=='original':assert eq(archive_original_exact(cand['raw'],archived['raw'],doc['archive_current_full_owner_exact']),arm['archive_selected_reproduction'])
   pp=pr if cand['execution_kind']=='joint' else None;probe=cand['execution_kind']=='stock';actual=arm['committed'];ns,i,j=replay(actual,plan,st,codecs,arch['trees'],actual['resource']['scope'],cur['resource'],pp,probe);inv+=i;lc+=j;counts['committed']+=1
   if built is None:l1=append_epoch(q,m,l0,g,p,[actual['receipt']])
   else:
    sc=actual['resource']['scope'];l1=append_current(q,m,l0,built,actual['receipt'],dict(owner_sha=sc['owner_sha'],root_sha=sc['root_sha'],tick=sc['tick'],action_sha=sc['action_sha']))
   v,seen=validate(q,m,l1);facts={(int(i),int(j)) for i,j in zip(*np.nonzero(seen))};assert digest(sorted(facts))==lock['requested_facts_sha'] and len(facts)==lock['requested_coordinates']
   used=F(*l1.spent)-F(*l0.spent);pending=sum((F(*b.mass) for z,j in enumerate(ns.cursor) for b in plan.batches[z][j:]),F(0));remaining=F(*l1.budget)-F(*l1.spent);assert pending<=remaining
   nx=arm['next'];pre2=arm['next_scope'];sc=nx['resource']['scope'];assert sc['owner_sha']==pre2['owner_sha'] and sc['root_sha']==pre2['root_sha'] and sc['tick']==TICK+1 and eq(pre2['resource'],actual['resource']['post'])
   ns2,i,j=replay(nx,plan,ns,codecs,arch['trees'],sc,pre2['resource']);inv+=i;lc+=j;counts['next_no_drive']+=1;assert nx['actual_tonic_units']==0
   l2=append_no_dose(q,m,l1,plan,ns,nx['receipt']);e=float(np.max(abs(v[seen]-q.packet.h()[seen])));la=arm['actual_ledger']
   assert F(*la['current_mass'])==used and F(*la['current_spent'])==F(*l1.spent) and F(*la['remaining_budget'])==remaining and F(*la['remaining_nominal_pending'])==pending and la['measured_error']==e and la['current_ledger_seal']==l1.seal and la['after_no_drive_ledger_seal']==l2.seal and F(*la['after_no_drive_spent'])==F(*l2.spent)
   summary.update(branch_inverse_checks=inv,actual_local_checks=lc,actual_ledger=la,actual_tonic_units=actual['actual_tonic_units'],actual_requested_facts=len(facts),actual_current_next_parity=True)
  else:assert arm['status']=='current_candidate_refused_no_positive_commit' and not proof['status']=='qualified' and 'committed' not in arm and 'next' not in arm
  assert counts==arm['counts'];checked_ticks+=counts['committed']+counts['next_no_drive'];checked_spec+=counts['shadow']+counts['stock_probe']+counts['active_preview'];out['arms'][label]=summary
 assert out['prep']+checked_ticks==doc['physical_ticks'] and checked_spec==doc['preview_ticks']
 if doc['status']=='complete_actual_pair':
  c=compare_qualified(doc['arms']['original'],doc['arms']['alternate'],lock);assert eq(c,doc['comparison']);out['comparison']=c
 return out
if __name__=='__main__':print(json.dumps(audit(*[Path(v) for v in sys.argv[1:5]]),indent=2))

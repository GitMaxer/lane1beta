"""Independent archived prior, actual candidate-specific comparator, selected
raw native proof and separate actual commitment/no-dose custody replay."""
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
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as old_detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import body,need
from experiments.knowledge_core_unification.yellow.y590.plan import append_current
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y593.compare import append_no_dose,compare_qualified
from .lock import lock as make_lock,SEED,TICK
from .run import prior_exact,old_current_exact,fixed_specs,same_facts,PHASES
from .screen import probe,qualify,seal_selection

def audit(raw_path,archive_path,region_path,lock_path):
 b=raw_path.read_bytes();doc=json.loads(b);lock=json.loads(lock_path.read_text());body(lock);need(eq(make_lock(archive_path,region_path),lock) and doc['seed']==SEED,'actual locked multipath archived scope')
 out=dict(seed=SEED,tick=TICK,status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),lock_sha=lock['sha'],physical_ticks=doc['physical_ticks'],preview_ticks=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=doc['warmup_ticks'],prior_counts=doc['prior_counts'],candidate_counts=doc['counts'],physical_authority=False,energy_authority=False,pure_geometry_authority=False,complete_route_authority=False,arms={})
 if doc['status']=='fixed_panel_refusal_or_engineering_failure':out.update(engineering_partial_unverified=True,error=doc.get('error'));return out
 assert doc['lock_sha']==lock['sha'] and doc['training_ticks']==20 and doc['warmup_ticks']==8
 arc=json.loads(archive_path.read_text());a=arc['arms']['frontier_remap'];arow=next(r for r in a['continuation']['records'] if r['receipt']['frame']['tick']==TICK);origin=next(z for z in arow['candidates'] if z['subset']==arow['selected']);cur=doc['current_scope'];rest=doc['prepared_scope']
 assert eq(doc['warmup'],arc['warmup']) and rest['rng']==lock['archive_rest_rng'] and rest['clock']==lock['archive_rest_clock'] and rest['weight']==lock['frozen_weight'] and doc['archive_rest_full_owner_exact']==(rest['owner_sha']==lock['archive_rest_owner_sha'])
 assert cur['root_sha']==lock['archive_current_root_sha'] and cur['clock']==[TICK-1,TICK-1] and cur['rng']==lock['archive_current_rng'] and cur['weight']==lock['frozen_weight'] and cur['h_sha']==lock['h_sha'] and cur['source_pin']==lock['source_pin'] and doc['archive_current_full_owner_exact']==(cur['owner_sha']==lock['archive_current_owner_sha']) and doc['prepared_rest_rollback_exact']
 out.update(archive_current_root_exact=True,archive_current_full_owner_exact=doc['archive_current_full_owner_exact'],archive_rest_full_owner_exact=doc['archive_rest_full_owner_exact'],prepared_rest_rollback_exact=True,resource_scope=doc['resource_scope'])
 w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',arc['source'],'patient'));tt=[tree(t) for t in arc['trees']];need([BranchCodec.pin(t) for t in tt]==lock['tree_pins'],'archived actual native branch tree pins')
 g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(arc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);assert eq(asdict(p0),arc['plan']) and eq(asdict(g),arc['geometry']);l0=begin(q,m,rest['clock'][0],p0.budget,p0.scale)
 r0=doc['prior_prefix'];r1=doc['prior_residual'];assert eq(prior_exact(r0,a['prefix']['steps'][0]['records'][0]),doc['prior_prefix_reproduction']) and eq(prior_exact(r1,a['continuation']['records'][0]),doc['prior_residual_reproduction']) and r1['selected'] is None
 prefix=[r0['receipt']];l1=append_epoch(q,m,l0,g,p0,prefix);assert eq(asdict(l1),a['prefix']['ledger']);safe0=safety(a['root']['chemistry']);oldw=a['witness'];det=old_detached_plan(q,m,l1,tt,safe0,oldw);p,cc=det['plan'],det['codecs'];mp=oldw['result']['selected'];s=start(p,l1.next_tick-1);rows=[r1['receipt']];s,rr=transition(p,s,rows[0]['decision'],rows[0]['deliveries'],rows[0]['frame'],rows[0]['readback']);assert eq(rr,rows[0]);l=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],tt,safe0,oldw,rows);assert eq(asdict(l),doc['prefix_ledger']) and l.seal==lock['prefix_ledger_seal']
 expected_prior=dict(committed=2,preview=2+len(r0['candidates'])+len(r1['candidates']));assert expected_prior==doc['prior_counts']
 safe=tuple(lock['safe']);route=tuple(lock['current_route']);ss=tuple(arow['selected']);specs,v=fixed_specs(q,m,l,tt,safe,route,p,s,mp,cc,ss,cur,lock);assert doc['current_region_sha']==v['result']['sha']
 # Actual current shadow current raw matches archived stock-only witness.
 sh=doc['shadow'];assert old_current_exact(sh['raw'],arow['shadow']['raw']) and sh['sha']==digest(sh['raw']) and sh['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True);replay(sh['raw'],p,s,cc,arc['trees'],sh['scope'],cur['resource']);counts={z:0 for z in PHASES};counts['shadow']=1
 for sp in lock['candidates']:
  ident=sp['id'];plan,st,codecs,sub,built=specs[ident];arm=doc['arms'][ident];stock=arm['stock_probe'];screen=probe(plan,st,codecs,arc['trees'],sp,stock,cur,safe,route);assert eq(screen,arm['screen']);counts['stock_probe']+=1
  if ident=='original':assert arm['archive_stock_exact'] and old_current_exact(stock['raw'],origin['raw'])
  active=arm.get('active_preview');cand,proof=qualify(plan,st,codecs,arc['trees'],sp,stock,screen,active,cur,safe,route);assert eq(cand,arm['candidate']) and eq(proof,arm['proof']);inv=screen['required_inverse_checks'];lc=screen['actual_local_checks']
  if active is not None:
   _,i,j=replay(active['raw'],plan,st,codecs,arc['trees'],active['scope'],cur['resource'],prepared=screen['prepared']);inv+=i;lc+=j;counts['active_preview']+=1
  summary=dict(status=arm['status'],screen=screen['status'],actual_stock_mass=screen['branch']['actual_mass'],nominal_current_mass=screen['branch']['nominal_mass'],actual_stock_inverse=screen['branch']['all_exact'],conditional_minimum_units=screen['local_cost_units'],local_statuses=screen['local_statuses'],actual_preview_qualified=proof['status']=='qualified',branch_inverse_checks=inv,actual_local_checks=lc,physical_authority=False)
  if arm['status']=='qualified_current_and_next_no_drive':
   actual=arm['committed'];assert proof['status']=='qualified' and digest(actual)==cand['sha'] and arm['current_rollback_exact'];pp=cand['prepared'] if cand['execution_kind']=='joint' else None;pr=cand['execution_kind']=='stock';ns,i,j=replay(actual,plan,st,codecs,arc['trees'],actual['resource']['scope'],cur['resource'],pp,pr);inv+=i;lc+=j;counts['committed']+=1
   if ident=='original':after=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],tt,safe0,oldw,rows+[actual['receipt']])
   else:
    sc=actual['resource']['scope'];after=append_current(q,m,l,built,actual['receipt'],dict(owner_sha=sc['owner_sha'],root_sha=sc['root_sha'],tick=sc['tick'],action_sha=sc['action_sha']))
   er=same_facts(q,m,l,after,lock);mass=F(*after.spent)-F(*l.spent);pending=sum((F(*b.mass) for z,j in enumerate(ns.cursor) for b in plan.batches[z][j:]),F(0));remaining=F(*after.budget)-F(*after.spent);assert mass*2**22==sp['current_mass_units'] and pending<=remaining
   nx=arm['next'];pre2=arm['next_scope'];sc=nx['resource']['scope'];assert sc['owner_sha']==pre2['owner_sha'] and sc['root_sha']==pre2['root_sha'] and sc['tick']==TICK+1 and eq(pre2['resource'],actual['resource']['post']);_,i,j=replay(nx,plan,ns,codecs,arc['trees'],sc,pre2['resource']);inv+=i;lc+=j;counts['next_no_drive']+=1;assert nx['actual_tonic_units']==0
   after2=append_no_dose(q,m,after,plan,ns,nx['receipt']);la=arm['actual_ledger'];assert F(*la['current_mass'])==mass and F(*la['current_spent'])==F(*after.spent) and F(*la['remaining_budget'])==remaining and F(*la['remaining_nominal_pending'])==pending and la['measured_error']==er and la['current_ledger_seal']==after.seal and la['after_no_drive_ledger_seal']==after2.seal and F(*la['after_no_drive_spent'])==F(*after2.spent)
   summary.update(branch_inverse_checks=inv,actual_local_checks=lc,committed=True,actual_ledger=la,actual_tonic_units=actual['actual_tonic_units'],actual_same_requested_coordinates=lock['requested_coordinates'],old_prefix_bitwise=True,actual_next_no_drive=True,current_rollback_exact=True)
  else:assert 'committed' not in arm and 'next' not in arm;summary.update(committed=False,actual_next_no_drive=False)
  out['arms'][ident]=summary
 sel=seal_selection(lock,cur,list(doc['arms'].values()));assert eq(sel,doc['selection']);out['selection']=dict(selected=sel['selected'],qualified_ids=sel['qualified_ids'],physical_authority=False)
 assert counts==doc['counts'] and doc['physical_ticks']==20+8+expected_prior['committed']+counts['committed']+counts['next_no_drive'] and doc['preview_ticks']==expected_prior['preview']+sum(counts[k] for k in PHASES[:3])
 comparisons={ident:compare_qualified(doc['arms']['original'],doc['arms'][ident],dict(lock,original_global_budget=lock['global_budget'])) for ident in sel['qualified_ids'] if ident!='original'} if doc['arms']['original']['status']=='qualified_current_and_next_no_drive' else {};assert eq(comparisons,doc['comparisons']);out['comparisons']=comparisons
 return out
if __name__=='__main__':print(json.dumps(audit(*[Path(v) for v in sys.argv[1:5]]),indent=2))

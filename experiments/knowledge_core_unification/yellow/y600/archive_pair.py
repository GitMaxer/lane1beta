"""Read-only actual Y596 same-root three-signature current+next replay with
Y600 per-current suffix and stock policy. No recreated missing continuation."""
import json,sys
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as initial_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y596.audit import audit as audit_y596
from .custody import suffix,advance
from .policy import reference_spec,alternatives,select_dynamic
from .observe import stock_proof

def run(raw,old,region,lock):
 prior=audit_y596(raw,old,region,lock);d=json.loads(raw.read_text());a=json.loads(old.read_text());k=json.loads(lock.read_text());need(d['status']=='complete_actual_fixed_three_signature_panel' and prior['status']==d['status'],'independently verified actual previous current pairs')
 seed=d['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source'],'patient'));tt=[tree(t) for t in a['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(a['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);l0=begin(q,m,a['rest_clock'][0],p0.budget,p0.scale);prefix=[d['prior_prefix']['receipt']];l1=append_epoch(q,m,l0,g,p0,prefix);oldw=a['arms']['frontier_remap']['witness'];safe0=safety(a['arms']['frontier_remap']['root']['chemistry']);det=initial_plan(q,m,l1,tt,safe0,oldw);p,cc=det['plan'],det['codecs'];mp=dict(facet_zone=oldw['result']['selected']['facet_zone'],facet_offset=oldw['result']['selected']['facet_offset']);s=start(p,l1.next_tick-1);rows=[d['prior_residual']['receipt']];s,rr=transition(p,s,rows[0]['decision'],rows[0]['deliveries'],rows[0]['frame'],rows[0]['readback']);need(eq(rr,rows[0]),'same prior actual no-drive receipt');l=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],tt,safe0,oldw,rows);need(eq(asdict(l),d['prefix_ledger']),'same actual archived prefix')
 cur=d['current_scope'];safe=tuple(k['safe']);route=tuple(k['current_route']);ref=reference_spec(q,m,l,tt,p,s,cc,mp,tuple(k['candidates'][0]['subset']),cur,safe,route);arm=d['arms']['original'];ro=stock_proof(ref,arm['stock_probe'],cur,p,s,cc,a['trees'],safe,route);need(ro['qualified'],'actual original stock candidate remains qualified');alts,region_receipt,wit=alternatives(q,m,l,tt,p,s,cc,mp,ref,ro,cur,safe,route);need(len(alts)==2,'both archived lower actual current signatures eligible under entire residual bound');ao=[];specs=[(ref,p,s,cc,mp,suffix(q,m,l,tt,p,s,cc,mp),None)]
 for spec,pp,st,codes,mapping,bound,built in alts:
  aid=spec['region_candidate_sha'];arm=d['arms'][aid];ob=stock_proof(spec,arm['stock_probe'],cur,pp,st,codes,a['trees'],safe,route);need(ob['qualified'],'actual archived alternative stock candidate remains qualified');ao.append(ob);specs.append((spec,pp,st,codes,mapping,bound,built))
 selection=select_dynamic(ref,ro,region_receipt,ao);need(selection['selected_id']=='remap:'+d['selection']['selected'],'same actual fixed earlier lower-dose selection')
 out=[];v0,s0=validate(q,m,l)
 for spec,pp,st,codes,mapping,bound,built in specs:
  ident=spec['region_candidate_sha'] or 'original';arm=d['arms'][ident];r=arm['committed']['receipt'];sc=arm['committed']['resource']['scope'];after,ns,receipt=advance(q,m,l,tt,pp,st,codes,mapping,r,dict(owner_sha=sc['owner_sha'],root_sha=sc['root_sha'],tick=sc['tick'],action_sha=sc['action_sha']),sc['owner_sha'],sc['root_sha'],tuple(r['frame']['active']),tuple(r['decision']['safe']),bound);need(receipt['full_requested'] and receipt['actual_added_count']==7 and receipt['actual_added_sha']==k['requested_facts_sha'],'exact actual same original seven fact custody')
  nx=arm['next']['receipt'];sc=arm['next']['resource']['scope'];b2=suffix(q,m,after,tt,pp,ns,codes,mapping);after2,ns2,r2=advance(q,m,after,tt,pp,ns,codes,mapping,nx,dict(owner_sha=sc['owner_sha'],root_sha=sc['root_sha'],tick=sc['tick'],action_sha=sc['action_sha']),sc['owner_sha'],sc['root_sha'],tuple(nx['frame']['active']),tuple(nx['decision']['safe']),b2);need(after2.spent==after.spent and F(*r2['actual_spent'])==0 and after2.seen==after.seen and after2.measured==after.measured and after2.next_tick==33,'actual next no-drive clock only')
  v,sn=validate(q,m,after);need(v[s0].tobytes()==v0[s0].tobytes() and int(sn.sum())==11 and not np.array_equal(sn,q.packet.h()>0) and unpair(after.spent)==F(*arm['actual_ledger']['current_spent']) and after.budget==l.budget and float(np.max(abs(v[sn]-q.packet.h()[sn])))==arm['actual_ledger']['measured_error'],'actual original ledger values/dose/error exact, full route still unobserved')
  out.append(dict(id=ident,actual_new_coords=receipt['actual_added_count'],prefix_bitwise=True,actual_current_mass=receipt['actual_spent'],actual_total_spent=after.spent,actual_after_no_drive_spent=after2.spent,remaining_pending_nominal=b2['remaining_nominal'],complete=False,physical_authority=False))
 result=dict(previous_stage='Y596 retrospective exact actual current+next',raw_sha=prior['raw_sha'],observations=out,selected=selection['selected_id'],additional_native_ticks=0,physical_authority=False);return dict(result,sha=digest(result))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))

"""Independent screen replay on previous Y593 actual stock probes; not new held
or tuning, no native ticks and no prospective authority."""
import json,sys
from pathlib import Path
from dataclasses import asdict
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,canonical_sig,need
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
from experiments.knowledge_core_unification.yellow.y593.lock import select_candidate
from experiments.knowledge_core_unification.yellow.y593.audit import audit as audit_y593
from .screen import probe,qualify

def run(raw,old,region,lock):
 prior=audit_y593(raw,old,region,lock);doc=json.loads(raw.read_text());a=json.loads(old.read_text());lck=json.loads(lock.read_text());need(doc['status']=='alternate_current_refusal_no_causal_pair' and prior['status']==doc['status'],'previous independently audited actual negative Y593')
 cur=doc['current_scope'];safe=tuple(lck['safe']);route=tuple(lck['native_route']);seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));tt=[tree(t) for t in a['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(a['source']['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt);st=start(p,60);l=begin(q,m,60,p.budget,p.scale);ss=tuple(lck['original_subset']);v=solve_current(q,m,l,tt,safe,route,p,st,g.facet_zone,g.facet_offset,cc,ss,cur['owner_sha'],cur['root_sha'],explicit=True);c=select_candidate(v);alt=_build_verified(q,m,l,tt,v,c['sha'])
 out={}
 for ident,plan,s,codecs,sub,sig in [('original',p,st,cc,ss,v['reference']['reference_signature']),('alternate',alt['plan'],start(alt['plan'],60),alt['codecs'],alt['subset'],alt['signature'])]:
  sp=dict(id=ident,signature_sha=digest(canonical_sig(sig)),plan_sha=plan.identity,subset=sub,action_sha=propose(plan,s,safe,sub,'correct')['sha'],current_mass_units=lck['original_nominal_current_units' if ident=='original' else 'alternate_nominal_current_units']);arm=doc['arms'][ident];stock=arm['stock_probe'];r=probe(plan,s,codecs,a['trees'],sp,stock,cur,safe,route);cand,proof=qualify(plan,s,codecs,a['trees'],sp,stock,r,arm.get('active_preview'),cur,safe,route);need(all(eq(cand[k],arm['candidate'][k]) for k in ('status','sha','execution_kind','prepared')) and eq(proof,arm['proof']),'same independently archived previous actual outcomes, no retune')
  out[ident]=dict(screen=r['status'],all_branch_inverse=r['branch']['all_exact'],actual_branch_mass=r['branch']['actual_mass'],local_min_units=r['local_cost_units'],actual_preview_qualified=proof['status']=='qualified',physical_authority=False)
 return dict(previous_stage='Y593 retrospective fixed actual',raw_sha=prior['raw_sha'],observations=out,additional_ticks=0,physical_authority=False)
if __name__=='__main__':print(json.dumps(run(*[Path(v) for v in sys.argv[1:5]]),indent=2))

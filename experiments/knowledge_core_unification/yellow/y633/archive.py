"""Actual previous five numeric refusal nominal cases, read-only exact
worst-literal-headroom alternative audit. No native or raw payload output."""
import json,sys,hashlib,time
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from experiments.knowledge_core_unification.yellow.y621.lock import channels
from experiments.knowledge_core_unification.yellow.y623.authority import observed
from .minimax import alternative

def archive(path):
 bytes_=path.read_bytes();doc=json.loads(bytes_);aud=json.loads(path.with_suffix('.audit.json').read_text());seed=doc['seed'];need(seed==28671 and aud['full_route_pair_exact'] and hashlib.sha256(bytes_).hexdigest()==aud['raw_sha'],'actual independently audited archived prior owner');w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(doc['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,doc['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick);need(eq(asdict(l),doc['shared_ledger']),'actual initial original ledger');rows=[]
 for row in doc['arms']['event_marginal']['records']:
  cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'actual original suffix');chosen=(p,s,cc,mp,bound)
  if 'stock_probe' in row:
   z=row['nomination']['selected']['zone'];b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);codes,mapping=b['codecs'],b['mapping'];stock=row['stock_probe'];de=stock['raw']['receipt']['deliveries'][z]
   if de is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0:
    ob=observed(q,m,l,tt,pp,st,codes,mapping,cur,safe,route,stock,doc['trees']);sc=ob['scope'];target=stock['raw']['receipt']['decision']['targets'][z];chs=channels(q,pp,mapping,codes[z],target);t=time.perf_counter();r=alternative(tt[z],unpack(de['base']),unpack(target),chs,sc,pp.scale,pp.branch_tol,ob['old_pending_units'],ob['remaining_global_units'],ob['search']);elapsed=time.perf_counter()-t;c=r.get('alternative');old=ob['search']['candidate'];o=dict(tick=row['tick'],zone=z,actual_original_numeric_refusal=True,status=r['status'],old_candidate_sha=old['sha'],old_target_sha=old['new_target']['sha'],old_exact_nominal_Q22=old['new_current_units'],old_full_pending_Q22=old['new_full_pending_units'],old_worst_literal_error=float(F(*r['original_worst_literal_error'])),old_worst_literal_headroom=float(F(*r['original_worst_literal_headroom'])),actual_original_branch_Q22=0,optimization_sha=digest(r.get('optimization')),counted_work=r.get('optimization',{}).get('counted_work'),threshold_queries=r.get('optimization',{}).get('threshold_queries'),local_seconds=elapsed,alternative=None,physical_authority=False)
    if 'best_worst_literal_error' in r:o.update(best_worst_literal_error=float(F(*r['best_worst_literal_error'])),best_worst_literal_headroom=float(F(*r['best_worst_literal_headroom'])),exact_fixed_mass=True,strict_error_reduction=float(F(*r['strict_error_reduction'])))
    if c:
     need(c['new_current_units']==old['new_current_units'] and c['new_full_pending_units']==old['new_full_pending_units'] and c['sha']!=old['sha'] and c['old_radius16_unchanged'] and not c['physical_authority'],'new strict nominal alternative same exact total/scope and unchanged radius/authority');o['alternative']=dict(sha=c['sha'],target_sha=c['new_target']['sha'],target_bytes_changed=r['alternative_target_bytes_changed'],mode=c['mode'],exact_nominal_Q22=c['new_current_units'],full_pending_Q22=c['new_full_pending_units'],worst_nominal_literal_error=c['nominal_source_error_max'],nominal_only=True,actual_literal_preview_guard_required=True,physical_authority=False);o['relative_nominal_error_reduction']=o['strict_error_reduction']/o['old_worst_literal_error'] if o['old_worst_literal_error'] else 0.
    rows.append(o)
   if row['selected_kind']=='committed_source_bound_candidate':chosen=(pp,st,codes,mapping,bnd)
  pp,st,codes,mapping,bnd=chosen;after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual original prior custody exact');l,p,s,cc,mp=after,pp,ns,codes,mapping
 need(len(rows)==5 and eq(asdict(l),doc['arms']['event_marginal']['final_ledger']),'all earlier actual numeric refusals retained');gains=[r for r in rows if r['alternative'] is not None];return stamp(dict(seed=seed,raw_archive_sha=aud['raw_sha'],actual_original_numeric_groups=5,exact_fixed_mass_optimization_groups=sum(r.get('exact_fixed_mass',False) for r in rows),strict_nominal_headroom_gain_groups=len(gains),ties_keep_original=sum(r['status']=='no_strict_gain_keep_original' for r in rows),bounded_unknown_refusal=sum('unknown' in r['status'] for r in rows),max_relative_nominal_error_reduction=max((r['relative_nominal_error_reduction'] for r in gains),default=0),additional_native_ticks=0,additional_speculative_native_ticks=0,actual_literal_preview_guard_required=True,physical_authority=False,production_activation=False,rows=rows))
if __name__=='__main__':print(json.dumps(archive(Path(sys.argv[1])),indent=2))

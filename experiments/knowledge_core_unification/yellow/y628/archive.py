"""Read-only actual five archived numeric-refusal option regions. Compare
old exact incumbent vs mathematically shifted bitset, same work and witness.
No native or raw source/weight output. Wall timings are local diagnostic."""
import json,sys,hashlib,time,itertools,statistics
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from unittest.mock import patch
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
from experiments.knowledge_core_unification.yellow.y623 import search as sm
from experiments.knowledge_core_unification.yellow.y619.mapping import exact_best,positive_entries,offers,Q
from experiments.knowledge_core_unification.yellow.y618.lattice import f
from .relative import exact_best_relative,widths
REPEATS=5

def timings(a,b,repeat=REPEATS):
 old=[];new=[];av=bv=None
 for j in range(repeat):
  for which,fn,vals in ((0,a,old),(1,b,new)) if j%2==0 else ((1,b,new),(0,a,old)):
   t=time.perf_counter_ns();v=fn();vals.append(time.perf_counter_ns()-t)
   if which==0:
    if av is None:av=v
    else:need(v==av,'stable old exact output across local timings')
   else:
    if bv is None:bv=v
    else:need(v==bv,'stable shifted exact output across local timings')
 need(av==bv,'exact old/shifted witness and work/unknown equality');return av,int(statistics.median(old)),int(statistics.median(new))

def archive(path):
 raw=path.read_bytes();doc=json.loads(raw);aud=json.loads(path.with_suffix('.audit.json').read_text());need(doc['seed']==28671 and aud['full_route_pair_exact'] and hashlib.sha256(raw).hexdigest()==aud['raw_sha'],'actual independently audited original numeric-refusal owner');seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(doc['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,doc['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick);need(eq(asdict(l),doc['shared_ledger']),'actual initial ledger');rows=[]
 for row in doc['arms']['event_marginal']['records']:
  cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'actual standard suffix');chosen=(p,s,cc,mp,bound)
  if 'stock_probe' in row:
   z=row['nomination']['selected']['zone'];b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);codes,mapping=b['codecs'],b['mapping'];stock=row['stock_probe'];de=stock['raw']['receipt']['deliveries'][z]
   if de is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0:
    ob=observed(q,m,l,tt,pp,st,codes,mapping,cur,safe,route,stock,doc['trees']);sc=ob['scope'];target=stock['raw']['receipt']['decision']['targets'][z];chs=channels(q,pp,mapping,codes[z],target);base=unpack(de['base']);q0=unpack(target);old_total=ob['old_current_units'];full=ob['old_pending_units'];remaining=ob['remaining_global_units'];entries=positive_entries(tt[z]);old_br=tuple(c['branch'] for c in chs);cache={};av=base.ravel();scale=f(pp.scale);tol=f(pp.branch_tol);src=f(1e-4)*scale
    for i,c in enumerate(chs):
     for branch in sorted(old_br):
      vals,_,unk=offers(av,c,branch,entries,scale,tol,src,old_total);need(not unk,'actual complete option set');cache[i,branch]=vals
    outcomes=[]
    for bs in itertools.permutations(old_br):
     lists=[cache[i,b] for i,b in enumerate(bs)];a=lambda:exact_best(lists,old_total);b0=lambda:exact_best_relative(lists,old_total);v,ot,nt=timings(a,b0);wid=widths(lists,old_total);need(not v[2],'actual no bounded unknown in original region');outcomes.append(dict(branch_assignment=list(bs),distinct_units=[len(x) for x in lists],width=wid,old_work=v[1],same_work=True,exact_feasible=v[0] is not None,exact_total=v[0]['total'] if v[0] else None,exact_same_witness=True,old_median_ns=ot,shifted_median_ns=nt))
    def orig():return sm.choose_mapping(tt[z],base,q0,chs,sc,pp.scale,pp.branch_tol,full,remaining)
    def relative():
     with patch.object(sm,'exact_best',exact_best_relative):return sm.choose_mapping(tt[z],base,q0,chs,sc,pp.scale,pp.branch_tol,full,remaining)
    rr,old_ns,new_ns=timings(orig,relative,3);need(rr['sha']==ob['search']['sha'] and rr['candidate'] is not None,'full generalized original/shifted exact search output identical actual nominal witness SHA');rows.append(dict(tick=row['tick'],zone=z,original_nominal_Q22=old_total,actual_original_numeric_zero=True,full_exact_result_sha=rr['sha'],typed_candidate_sha=rr['candidate']['sha'],same_complete_full_search_receipt=True,full_old_median_ns=old_ns,full_shifted_median_ns=new_ns,assignment_options=outcomes,physical_authority=False))
   if row['selected_kind']=='committed_source_bound_candidate':chosen=(pp,st,codes,mapping,bnd)
  pp,st,codes,mapping,bnd=chosen;after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual original ledger replay');l,p,s,cc,mp=after,pp,ns,codes,mapping
 need(eq(asdict(l),doc['arms']['event_marginal']['final_ledger']) and len(rows)==5,'all actual archived numeric refusals retained');allr=[r for row in rows for r in row['assignment_options']];app=[r for r in allr if r['width']['applicable']];old_time=sum(r['old_median_ns'] for r in app);new_time=sum(r['shifted_median_ns'] for r in app);full_old=sum(r['full_old_median_ns'] for r in rows);full_new=sum(r['full_shifted_median_ns'] for r in rows);return stamp(dict(seed=seed,raw_archive_sha=aud['raw_sha'],actual_original_numeric_refusal_groups=len(rows),actual_branch_assignment_regions=len(allr),actual_exact_feasible_regions=sum(r['exact_feasible'] for r in allr),old_work_same_count=sum(r['same_work'] for r in allr),exact_same_witness_count=sum(r['exact_same_witness'] for r in allr),full_result_byte_exact_count=sum(r['same_complete_full_search_receipt'] for r in rows),applicable_bitset_regions=len(app),old_absolute_bits_min=min(r['width']['old_absolute_bits'] for r in app),old_absolute_bits_max=max(r['width']['old_absolute_bits'] for r in app),relative_bits_min=min(r['width']['relative_bits'] for r in app),relative_bits_max=max(r['width']['relative_bits'] for r in app),old_to_relative_bit_domain_ratio_min=min(r['width']['old_absolute_bits']/r['width']['relative_bits'] for r in app),old_to_relative_bit_domain_ratio_max=max(r['width']['old_absolute_bits']/r['width']['relative_bits'] for r in app),sum_assignment_old_median_ns=old_time,sum_assignment_shifted_median_ns=new_time,diagnostic_assignment_wall_ratio=old_time/new_time,sum_full_old_median_ns=full_old,sum_full_shifted_median_ns=full_new,diagnostic_full_search_wall_ratio=full_old/full_new,local_timing_repeats=REPEATS,local_full_timing_repeats=3,rows=rows,additional_native_ticks=0,additional_speculative_native_ticks=0,physical_authority=False,production_activation=False))
if __name__=='__main__':print(json.dumps(archive(Path(sys.argv[1])),indent=2))

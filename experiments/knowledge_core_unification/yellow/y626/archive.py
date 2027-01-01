"""Independent read-only fixed actual four-owner paired archive replay.
No extra native tick, no skipped actual probe, no counterfactual authority."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from .prescreen import screen,observed_match

def owner(path):
 bytes_=path.read_bytes();doc=json.loads(bytes_);aud=json.loads(path.with_suffix('.audit.json').read_text());seed=doc['seed'];need(aud['full_route_pair_exact'] and hashlib.sha256(bytes_).hexdigest()==aud['raw_sha'] and doc['status']=='complete_paired_attempt','actual independently audited complete original pair');w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);need([BranchCodec.pin(t) for t in tt]==doc['tree_pins'],'actual tree pins');g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l0=begin(q,m,doc['shared_scope']['clock'][0],p0.budget,p0.scale);s0=start(p0,l0.start_tick);need(eq(asdict(l0),doc['shared_ledger']),'actual initial source ledger');results=[];counts=Counter();keys=set()
 for mode,arm in doc['arms'].items():
  l,p,s,cc,mp=l0,p0,s0,cc0,mp0
  for row in arm['records']:
   counts['actual_route_ticks']+=1;cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'original actual full suffix');b,wit=screen(q,m,l,tt,p,s,cc,mp,cur,safe,row['panel'],row['nomination'],row['shadow'],doc['trees']);counts[wit['status']]+=1;need(not wit['actual_original_stock_observed'] and not wit['actual_original_numeric_refusal'] and not wit['skip_original_probe_authority'] and not wit['physical_authority'],'pre-observed shadow arithmetic never actual original or skip permission');chosen=(p,s,cc,mp,bound)
   if 'stock_probe' in row:
    counts['actual_original_probes']+=1;need(b is not None,'actual candidate probe has exact observed shadow base in this archive');pp,st,codes,mapping,bnd=b['plan'],b['state'],b['codecs'],b['mapping'],b['suffix'];need(eq(asdict(pp),row['bound_plan']) and eq(mapping,row['bound_mapping']) and eq(bnd,row['bound_suffix']),'independent original candidate binding exact');ob=observed_match(q,m,l,tt,p,s,cc,mp,cur,safe,row['panel'],row['nomination'],row['shadow'],row['stock_probe'],doc['trees'],wit);counts['actual_pre_application_exact']+=int(ob['exact_pre_application_match']);counts['actual_predicted_delivery_exact']+=int(ob['exact_predicted_delivery_match']);counts['actual_original_numeric_refusal']+=int(ob['actual_original_numeric_refusal']);counts['arithmetic_predicted_numeric_zero']+=int(wit['arithmetic']['predicted_status']=='numeric_refusal');keys.add((seed,cur['root_sha'],wit['original_bound_action_sha']));results.append(dict(seed=seed,mode=mode,tick=row['tick'],zone=wit['zone'],current_root_sha=cur['root_sha'],actual_shadow_sha=wit['actual_shadow_sha'],original_nominal_action_sha=wit['original_bound_action_sha'],actual_shadow_base_sha=wit['actual_shadow_base_sha'],actual_shadow_pre_application_sha=wit['actual_shadow_pre_application_sha'],original_actual_base_sha=ob.get('actual_original_base_sha'),original_actual_pre_application_sha=ob.get('actual_original_pre_application_sha'),predicted_status=wit['arithmetic']['predicted_status'],actual_original_status=ob.get('actual_original_delivery_status'),predicted_mass=wit['arithmetic']['predicted_mass'],actual_original_mass=ob.get('actual_original_mass'),actual_original_numeric_refusal=ob['actual_original_numeric_refusal'],exact_pre_application_match=ob['exact_pre_application_match'],exact_predicted_delivery_match=ob['exact_predicted_delivery_match'],physical_authority=False,skip_original_probe_authority=False))
    if row['selected_kind']=='committed_source_bound_candidate':need(row.get('execution','ordinary_original_candidate')=='ordinary_original_candidate','fixed archive ordinary actual actions only');chosen=(pp,st,codes,mapping,bnd)
   else:need(b is None,'no actual candidate proof when archived route is inactive/missing nominee or binding');counts['explicit_no_original_candidate']+=1
   pp,st,codes,mapping,bnd=chosen;after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual original ordinary route ledger replay');l,p,s,cc,mp=after,pp,ns,codes,mapping
  need(eq(asdict(l),arm['final_ledger']),'actual original final complete ledger')
 return dict(seed=seed,raw_sha=aud['raw_sha'],counts=dict(counts),observations=results,distinct_current_actions=len(keys),physical_authority=False)

def archive(y611,y625):
 rows=[owner(y611/f'{s}.json') for s in (28671,28673,28677)]+[owner(y625/'28711.json')];total=Counter();keys=set()
 for o in rows:
  total.update(o['counts']);keys.update((r['seed'],r['current_root_sha'],r['original_nominal_action_sha']) for r in o['observations'])
 return stamp(dict(fixed_archive_owners=[28671,28673,28677,28711],owners=rows,total=dict(total),actual_distinct_current_actions=len(keys),actual_earlier_separately_executed_candidate_probes=total['actual_original_probes'],additional_native_ticks=0,additional_speculative_native_ticks=0,actual_original_probe_skips=0,physical_authority=False,skip_original_probe_authority=False,production_activation=False))
if __name__=='__main__':print(json.dumps(archive(*map(Path,sys.argv[1:])),indent=2))

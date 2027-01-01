"""Read-only actual earlier selected native previews, independently replay
literal projection before consulting separate actual committed custody.
No native computations or fake preview ledger append."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from .literal import ordinary,typed_earlier,projected_literal
from .test_literal import synthetic

def init(doc):
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(doc['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,doc['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick);need(eq(asdict(l),doc['shared_ledger']),'actual initial source global ledger');return q,m,tt,l,p,s,cc,mp

def ordinary_owner(path):
 b=path.read_bytes();doc=json.loads(b);aud=json.loads(path.with_suffix('.audit.json').read_text());need(aud['full_route_pair_exact'] and hashlib.sha256(b).hexdigest()==aud['raw_sha'],'actual independently audited earlier full route');q,m,tt,l0,p0,s0,cc0,mp0=init(doc);results=[];route_ticks=0
 for mode,arm in doc['arms'].items():
  l,p,s,cc,mp=l0,p0,s0,cc0,mp0
  for row in arm['records']:
   route_ticks+=1;cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'actual original suffix');chosen=(p,s,cc,mp,bound);pr=None;w=None
   if row['selected_kind']=='committed_source_bound_candidate':
    need(row.get('execution','ordinary_original_candidate')=='ordinary_original_candidate','fixed archive ordinary positive only');b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);codes,mapping=b['codecs'],b['mapping'];chosen=(pp,st,codes,mapping,bnd);qual=row['candidate_proof'];need(qual['qualified'],'actual earlier qualified native preview');is_joint=qual['execution_kind']=='joint';preview=row['active_preview'] if is_joint else row['stock_probe'];pr=row['conditional_stage']['prepared'] if is_joint else None;need(preview['sha']==row['selected_preview_sha'],'actual earlier selected preview identity');w=ordinary(q,m,l,tt,pp,st,codes,mapping,cur,safe,route,preview,doc['trees'],pr,not is_joint);need(not w['physical_authority'] and not w['actual_ledger_write'] and w['projection']['actual_fact_count']==0,'hypothetical projection never actual append before consulting later committed receipt')
   pp,st,codes,mapping,bnd=chosen;need(row['selected_preview_sha']==digest(row['actual']),'actual separately committed raw parity');after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual ordinary postcommit ledger replay')
   if w is not None:
    proj=w['projection'];vv,ss=validate(q,m,after);need(proj['literal_projection_eligible'] and proj['projected_measured_sha']==after.measured['sha'] and proj['projected_seen_sha']==after.seen['sha'] and proj['projected_literal_count']==cust['actual_added_count'] and proj['projected_max_total_error']==float(np.max(abs(vv[ss]-q.packet.h()[ss]),initial=0)),'projected literal bytes independently equal later actual selected commit only');results.append(dict(seed=doc['seed'],mode=mode,tick=row['tick'],preview_sha=w['preview_sha'],projection_sha=proj['sha'],actual_inverse_checks=w['actual_inverse_checks'],actual_local_checks=w['actual_local_checks'],projected_literal_count=proj['projected_literal_count'],projected_max_new_error=proj['projected_max_new_error'],projected_max_total_error=proj['projected_max_total_error'],literal_projection_eligible=True,actual_separate_commit_bytes_exact=True,physical_authority=False))
   l,p,s,cc,mp=after,pp,ns,codes,mapping
  need(eq(asdict(l),arm['final_ledger']),'actual final ordinary source ledger')
 return dict(seed=doc['seed'],raw_sha=aud['raw_sha'],actual_route_ticks=route_ticks,actual_ordinary_previews=len(results),observations=results)

def typed_owner(path):
 raw=path.read_bytes();doc=json.loads(raw);aud=json.loads(path.with_suffix('.audit.json').read_text());need(aud['fixed_current_pair_exact'] and aud['alternate']['actual_commit'] and hashlib.sha256(raw).hexdigest()==aud['raw_sha'],'actual independently audited earlier fixed typed panel');q,m,tt,l,p,s,cc,mp=init(doc)
 for row in doc['prior']:
  cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'actual earlier original prior suffix');chosen=(p,s,cc,mp,bound)
  if row['selected_kind']=='committed_source_bound_candidate':
   b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);chosen=(pp,st,b['codecs'],b['mapping'],bnd)
  pp,st,codes,mapping,bnd=chosen;after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual earlier original prior physical selected receipt numeric replay');l,p,s,cc,mp=after,pp,ns,codes,mapping
 row=doc['baseline'];cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);need(eq(cur,doc['current_scope']) and eq(asdict(l),doc['current_ledger']) and row['reason']=='stock_branch_inverse_refusal' and row['selected_kind']=='committed_stock_no_drive','actual original numeric-refused zero baseline current exact');b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);codes,mapping=b['codecs'],b['mapping'];alt=doc['alternate'];qual=alt['qualification'];need(qual['qualified'],'actual earlier typed candidate qualified before later commit');joint=qual['execution_kind']=='joint';preview=alt['active_preview'] if joint else alt['stock_probe'];pr=alt['stage']['prepared'] if joint else None;need(preview['sha']==qual['candidate_preview_sha'],'actual earlier selected typed preview raw identity');w=typed_earlier(q,m,l,tt,pp,st,codes,mapping,cur,safe,route,row['stock_probe'],doc['trees'],alt['typed'],preview,pr,not joint);proj=w['projection'];need(not w['actual_ledger_write'] and not w['physical_authority'] and proj['actual_fact_count']==0,'typed preview does not grant actual fact');need(digest(alt['actual'])==preview['sha'] and alt['actual_raw_parity'] and proj['literal_projection_eligible'] and proj['projected_measured_sha']==alt['after']['measured']['sha'] and proj['projected_seen_sha']==alt['after']['seen']['sha'] and proj['projected_max_total_error']==alt['custody']['max_error'] and proj['projected_literal_count']==alt['custody']['actual_new_count'],'actual typed precommit hypothetical projection agrees exactly with separate later committed custody bytes');return dict(seed=doc['seed'],tick=doc['current_ledger']['next_tick'],raw_sha=aud['raw_sha'],preview_sha=w['preview_sha'],typed_map_sha=w['typed_map_sha'],projection_sha=proj['sha'],actual_inverse_checks=w['actual_inverse_checks'],actual_local_checks=w['actual_local_checks'],projected_literal_count=proj['projected_literal_count'],projected_max_new_error=proj['projected_max_new_error'],projected_max_total_error=proj['projected_max_total_error'],old_observed_count=proj['old_observed_count'],literal_projection_eligible=True,actual_separate_commit_bytes_exact=True,physical_authority=False)

def archive(y611,y625,y621):
 rows=[ordinary_owner(y611/f'{s}.json') for s in (28671,28673,28677)]+[ordinary_owner(y625/'28711.json')];typed=typed_owner(y621/'28671.json');allr=[r for row in rows for r in row['observations']];q,m,l,p,s,r,ob=synthetic();z=ob[0][2];want=unpack(r['deliveries'][z]['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);branch_err=float(np.max(abs(np.asarray(r['readback'][z])-want)));x=projected_literal(q,m,l,p,s,r,ob,digest('synthetic negative fixture only'));need(any(r['qualified']) and branch_err<=p.branch_tol and not x['literal_projection_eligible'] and x['projected_max_new_error']>x['source_tolerance'],'synthetic adversarial branch-qualified literal refusal');return stamp(dict(ordinary_owners=rows,earlier_fixed_typed_preview=typed,actual_ordinary_qualified_previews=len(allr),actual_ordinary_route_ticks=sum(r['actual_route_ticks'] for r in rows),actual_ordinary_projected_bytes_match_later_commits=sum(r['actual_separate_commit_bytes_exact'] for r in allr),actual_ordinary_max_literal_error=max(r['projected_max_total_error'] for r in allr),actual_typed_projected_preview_count=1,actual_typed_projected_bytes_match_later_commit=True,synthetic_counterexample=dict(physical_authority=False,native_execution=False,branch_qualified=True,synthetic_scale=l.scale,synthetic_branch_error=branch_err,branch_tolerance=p.branch_tol,projected_literal_error=x['projected_max_new_error'],literal_tolerance=x['source_tolerance'],literal_projection_eligible=False,actual_ledger_write=False),additional_native_ticks=0,additional_speculative_native_ticks=0,physical_authority=False,actual_ledger_write=False,production_activation=False))
if __name__=='__main__':print(json.dumps(archive(*map(Path,sys.argv[1:])),indent=2))

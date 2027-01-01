"""Actual nominated candidate stock/conditional tonic qualification.
Unchanged current shared cap and honest actual committed cumulative tonic.
No alternate nomination or physical authority; separate actual commit mandatory.
"""
from dataclasses import asdict
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y557.plan import propose
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,verify_prepared
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y596.screen import check_stock,archive_representation
LL=tuple(LocalLimits() for _ in range(4));TICK_CAP=768;TOTAL_CAP=6144

def stock_stage(nom,stock,cur,p,s,codes,trees_raw,safe,route,spent_before):
 body(nom);z=nom['selected']['zone'];d=propose(p,s,safe,(z,),'correct');scope=asdict(Scope(cur['owner_sha'],cur['root_sha'],d['sha'],d['tick'],4,'observed_current'));raw=stock['raw'];need(stock['scope']==scope and stock['sha']==digest(raw) and stock['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True) and nom['owner_sha']==cur['owner_sha'] and nom['root_sha']==cur['root_sha'] and nom['tick']==s.next_tick and tuple(raw['receipt']['frame']['active'])==tuple(route) and raw['actual_tonic_units']==0,'actual same-current nominated stock comparator/root rollback')
 _,inv,j=replay(archive_representation(raw),p,s,codes,trees_raw,scope,cur['resource'],probe=True);b=check_stock(raw,p,s,(z,));shared=SharedLimits(TICK_CAP,TOTAL_CAP,spent_before,'local');pr=prepare(Scope(**scope),raw['stock_rows'],(z,),LL,shared);need(verify_prepared(pr),'actual current same action exact local conditional minimum')
 allowed=bool(b['all_exact'] and pr['status']=='prepared_full_conditional');local=pr['joint']['local'][z];minimum=local['cost_units'] if local['ready'] else None
 return stamp(dict(status='conditional_preview_only' if allowed else 'stock_branch_inverse_refusal' if not b['all_exact'] else 'conditional_local_or_cumulative_cap_refusal',nomination_sha=nom['sha'],stock_sha=stock['sha'],spent_before_units=spent_before,remaining_tonic_units=shared.remaining,local_minimum_units=minimum,prepared=pr,branch=b,admitted_to_exact_preview=allowed,actual_stock_inverse_checks=inv,actual_local_checks=j,physical_authority=False))

def qualify(nom,stock,stage,active,cur,p,s,codes,trees_raw,safe,route,spent_before):
 need(digest(stock_stage(nom,stock,cur,p,s,codes,trees_raw,safe,route,spent_before))==digest(stage),'exact same-current prior stock stage replay');z=nom['selected']['zone'];raw=stock['raw'];candidate=stock;kind=None;pr=stage['prepared'];extra_inv=extra_local=0
 if stage['admitted_to_exact_preview']:
  if stage['local_minimum_units']==0:need(active is None,'stock only when exact zero conditional tonic');kind='stock'
  else:
   need(active is not None and active['scope']==stock['scope'] and active['restored']==stock['restored'] and active['sha']==digest(active['raw']) and tuple(active['raw']['receipt']['frame']['active'])==tuple(route),'actual independently executed current staged active preview exact same root and candidate');candidate=active;raw=active['raw'];kind='joint';_,extra_inv,extra_local=replay(archive_representation(raw),p,s,codes,trees_raw,active['scope'],cur['resource'],prepared=pr)
 else:need(active is None,'conditional refusal never active preview')
 mass=sum((F(*v['mass']) for v in raw['receipt']['deliveries'] if v is not None),F(0));u=raw['actual_tonic_units'];ok=bool(kind is not None and raw['receipt']['qualified'][z] and u==stage['local_minimum_units'] and (kind!='joint' or raw['joint_local_group']['verified']) and mass*2**22==nom['selected']['current_mass_units'] and type(u) is int and 0<=u<=stage['remaining_tonic_units'] and spent_before+u<=TOTAL_CAP)
 proof=stamp(dict(status='actual_nominated_preview_qualified' if ok else 'actual_nominated_preview_refused',nomination_sha=nom['sha'],stage_sha=stage['sha'],candidate_preview_sha=candidate['sha'],execution_kind=kind,actual_preview_mass=[mass.numerator,mass.denominator],actual_preview_tonic_units=u,qualified=ok,actual_branch_inverse_checks=stage['actual_stock_inverse_checks']+extra_inv,actual_local_checks=stage['actual_local_checks']+extra_local,physical_authority=False,actual_commit_required=True));return candidate,proof

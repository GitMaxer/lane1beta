"""Read-only arithmetic prescreen at an actually observed same-current
no-drive shadow D.step base. NO actual original stock-refusal authority,
no native event/branch authority, no policy to skip actual stock probe.
"""
from dataclasses import asdict
from fractions import Fraction as F
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,deliver
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y557.plan import propose
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y596.screen import archive_representation
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
PRE_KEYS=('raw_input','prior_v','dt','tick','chemistry','tree_sha')

def eq(a,b):return digest(a)==digest(b)
def arithmetic(base_pack,target_pack):
 """Independent exact existing radius16 allocator at one read-only actual
 observed base, no future input or physical action. A zero result is a
 mathematical prediction at THIS base, not an actual candidate refusal.
 """
 x=unpack(base_pack);q=unpack(target_pack);need(x.dtype==q.dtype==np.float32 and x.size==q.size and np.isfinite(x).all() and np.isfinite(q).all() and np.all(q>=0) and np.any(q>0),'exact current finite original branch nominal and observed FP32 same shape');res=deliver(target_pack,x,adjust=allocate,radius=16);need(res['status'] in ('exact','numeric_refusal') and res['base']['sha']==base_pack['sha'],'fixed original numeric allocator and exact observed base only');return stamp(dict(status='predicted_exact_representable_at_shadow_base' if res['status']=='exact' else 'predicted_numeric_zero_at_shadow_base',actual_original_stock_observed=False,actual_original_numeric_refusal=False,predicted_status=res['status'],predicted_mass=res['mass'],predicted_configured_sha=res['configured']['sha'],predicted_realized_sha=res['realized']['sha'],predicted_configured_pack_sha=digest(res['configured']),predicted_realized_pack_sha=digest(res['realized']),actual_shadow_base_sha=base_pack['sha'],original_nominal_target_sha=target_pack['sha'],radius=16,physical_authority=False,skip_original_probe_authority=False))

def _wrapped(o,raw,cur,action,tick):
 sc=asdict(Scope(cur['owner_sha'],cur['root_sha'],action,tick,4,'observed_current'));need(o['sha']==digest(raw) and eq(o['scope'],sc) and o['physical_authority'] is False and o['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True),'exact same-current actual owner/root/action/clock and complete receipt rollback');return sc

def screen(q,m,l,trees,p,s,cc,mp,cur,safe,panel,nom,shadow,trees_raw):
 """Use only immutable pre-shadow original nomination and actual current
 no-drive shadow. Current actual physical candidate binding is independently
 replayed before arithmetic. No stock candidate or later output read.
 """
 body(panel);body(nom);need(cur['clock']==[l.next_tick-1]*2 and cur['source_pin']==l.source_pin and cur['h_sha']==l.h_sha and q.validate(m).h_sha==l.h_sha and tuple(safety(cur['resource']))==tuple(safe) and nom['owner_sha']==cur['owner_sha'] and nom['root_sha']==cur['root_sha'] and nom['tick']==l.next_tick and nom['panel_sha']==panel['sha'],'actual immutable current source/clock/root/pre-shadow nominal scope');bound=suffix(q,m,l,trees,p,s,cc,mp);raw=shadow['raw'];r=raw['receipt'];d=r['decision'];need(eq(d,propose(p,s,safe,(),'correct')) and not any(r['qualified']) and raw['actual_tonic_units']==0 and all(x is None or F(*x['mass'])==0 for x in r['deliveries']),'genuine actual no-drive same-current shadow, no positive source or tonic or factual authority');sc=_wrapped(shadow,raw,cur,d['sha'],l.next_tick);_,inv,j=replay(archive_representation(raw),p,s,cc,trees_raw,sc,cur['resource']);need(inv==0 and j==0,'actual no-drive shadow cannot contain new physical branch or applied local proof');route=tuple(r['frame']['active']);proposal=nom['selected'];common=dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,old_full_suffix_sha=bound['sha'],original_nomination_sha=nom['sha'],original_panel_sha=panel['sha'],actual_shadow_sha=shadow['sha'],actual_current_route=list(route),current_safe=list(safe),actual_original_stock_observed=False,actual_original_numeric_refusal=False,physical_authority=False,skip_original_probe_authority=False)
 if proposal is None:return None,stamp(dict(common,status='no_original_nominee_refusal'))
 z=proposal['zone'];common['zone']=z
 if z not in route or not safe[z]:return None,stamp(dict(common,status='original_nominee_inactive_or_unsafe_refusal'))
 try:b,pp,st,bnd=verify_binding(q,m,l,trees,safe,route,cur,panel,nom)
 except ValueError as ex:
  if str(ex) not in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution'):raise
  return None,stamp(dict(common,status='original_route_binding_refusal'))
 target=propose(pp,st,safe,(z,),'correct')['targets'][z];br=raw['branch_rows'][z];de=r['deliveries'][z];codes,mapping=b['codecs'],b['mapping'];bundle=dict(plan=pp,state=st,codecs=codes,mapping=mapping,suffix=bnd)
 if br is None or de is None:return None,stamp(dict(common,status='missing_actual_shadow_dendrite_base_refusal',original_bound_plan_sha=pp.identity,original_target_sha=target['sha']))
 need(all(k in br for k in PRE_KEYS) and cc[z] is not None and codes[z] is not None and br['tree_sha']==cc[z].tree_sha==codes[z].tree_sha==BranchCodec.pin(trees[z]) and tuple(br['tick'])==(l.next_tick,l.next_tick) and br['chemistry']['tick']==l.next_tick and np.isfinite(unpack(br['prior_v'])).all() and math.isfinite(br['dt']) and br['dt']>0 and de['status']=='no_target' and de['base']['sha']==br['raw_input']['sha'] and F(*de['mass'])==0 and not unpack(de['realized']).any(),'actual no-drive D.step pre-application raw input/prior/chem/tree pin and zero current delivery')
 if not safety(br['chemistry'])[z]:return None,stamp(dict(common,status='actual_current_shadow_chemistry_unsafe_refusal',original_bound_plan_sha=pp.identity,original_target_sha=target['sha']))
 pred=arithmetic(br['raw_input'],target);w=stamp(dict(common,status=pred['status'],original_bound_plan_sha=pp.identity,original_bound_action_sha=propose(pp,st,safe,(z,),'correct')['sha'],original_bound_suffix_sha=bnd['sha'],original_target_sha=target['sha'],actual_shadow_pre_application_sha=digest({k:br[k] for k in PRE_KEYS}),actual_shadow_base_sha=br['raw_input']['sha'],actual_shadow_prior_sha=br['prior_v']['sha'],tree_sha=br['tree_sha'],arithmetic=pred));return bundle,w

def observed_match(q,m,l,trees,p,s,cc,mp,cur,safe,panel,nom,shadow,stock,trees_raw,witness):
 """Independent later observation, only for archive/pair validation. A
 mismatch/absence refuses; a match describes actual observed original
 candidate arithmetic, not event/field or authority to skip in future.
 """
 body(witness);b,w=screen(q,m,l,trees,p,s,cc,mp,cur,safe,panel,nom,shadow,trees_raw);need(eq(w,witness),'exact rederived pre-candidate arithmetic witness');need(b is not None and witness['status'].startswith('predicted_'),'no arithmetic match if missing pre-observed base/nominee');z=w['zone'];pp,st,codes=b['plan'],b['state'],b['codecs'];raw=stock['raw'];r=raw['receipt'];d=r['decision'];target=propose(pp,st,safe,(z,),'correct')['targets'][z];need(eq(d,propose(pp,st,safe,(z,),'correct')) and d['sha']==w['original_bound_action_sha'] and raw['actual_tonic_units']==0 and tuple(r['frame']['active'])==tuple(w['actual_current_route']) and all(x is None or F(*x['mass'])==0 for j,x in enumerate(r['deliveries']) if j!=z),'actual original one current nominee stock branch probe, no peer source or applied tonic');sc=_wrapped(stock,raw,cur,d['sha'],l.next_tick);_,inv,j=replay(archive_representation(raw),pp,st,codes,trees_raw,sc,cur['resource'],probe=True);shbr=shadow['raw']['branch_rows'][z];stbr=raw['branch_rows'][z];de=r['deliveries'][z];common=dict(screen_sha=w['sha'],actual_original_stock_sha=stock['sha'],actual_original_stock_observed=True,actual_original_numeric_refusal=bool(de is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0),original_actual_inverse_checks=inv,original_actual_local_checks=j,physical_authority=False,skip_original_probe_authority=False)
 if stbr is None or de is None:return stamp(dict(common,status='missing_actual_original_input_or_delivery_refusal',exact_pre_application_match=False,exact_predicted_delivery_match=False))
 exact=all(eq(shbr[k],stbr[k]) for k in PRE_KEYS);pred=w['arithmetic'];same=exact and stbr['raw_input']['sha']==de['base']['sha']==pred['actual_shadow_base_sha'] and target['sha']==pred['original_nominal_target_sha'] and de['status']==pred['predicted_status'] and F(*de['mass'])==F(*pred['predicted_mass']) and de['configured']['sha']==pred['predicted_configured_sha'] and de['realized']['sha']==pred['predicted_realized_sha'] and digest(de['configured'])==pred['predicted_configured_pack_sha'] and digest(de['realized'])==pred['predicted_realized_pack_sha'];return stamp(dict(common,status='actual_original_preapplication_and_numeric_prediction_exact' if same else 'actual_original_base_or_arithmetic_mismatch_refusal',exact_pre_application_match=exact,exact_predicted_delivery_match=same,actual_original_base_sha=de['base']['sha'],actual_original_delivery_status=de['status'],actual_original_mass=de['mass'],actual_original_pre_application_sha=digest({k:stbr[k] for k in PRE_KEYS})))

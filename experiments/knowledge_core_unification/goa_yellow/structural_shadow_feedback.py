"""Detached structural shadow feedback with explicit caller utility.

Only actual public GOA graph dispatch; final independently audited structural
interval/optimum, not a fact or inference of identity. No external receipt
or graph result accepted as evidence. Same-process trust as shadow_feedback.
"""
from dataclasses import dataclass, fields, replace
from hmac import compare_digest
import json
try:
    from .shadow_feedback import ShadowFeedback,ShadowAttempt,ShadowReview,FEEDBACK_FEE,Q_SCALE
    from .cognitive_menu import GraphIntent,CognitiveResult,GraphWork,dispatch
    from .extraction import GraphRequest
    from .hkb_direct import _binding_current
    from .proofs import MAX_WORK
    from .anytime_cover import AuditedInterval
    from .incremental_interval import IncrementalIntervalStep
    from .qualified_hybrid_interval import HybridIntervalRead
    from .root_certificate import RootCertificateResult
except ImportError:
    from shadow_feedback import ShadowFeedback,ShadowAttempt,ShadowReview,FEEDBACK_FEE,Q_SCALE
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import GraphIntent,CognitiveResult,GraphWork,dispatch
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import _binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import MAX_WORK
    from experiments.knowledge_core_unification.goa_yellow.anytime_cover import AuditedInterval
    from experiments.knowledge_core_unification.goa_yellow.incremental_interval import IncrementalIntervalStep
    from experiments.knowledge_core_unification.goa_yellow.qualified_hybrid_interval import HybridIntervalRead
    from experiments.knowledge_core_unification.goa_yellow.root_certificate import RootCertificateResult

ELIGIBLE={
 'maximum_compatibility':('independent_certificate','static_color','reference_color','reference_plain'),
 'compatibility_interval':('escrow_cover','incremental_partition','hybrid_three'),
}

@dataclass(frozen=True)
class StructuralUtility:
    purpose:str
    max_gap:int
    precision_bonus_q16:int=0
    cost_q16:int=6554
    def __post_init__(self):
        if self.purpose not in ELIGIBLE or type(self.max_gap) is not int or not 0<=self.max_gap<=128 or (self.purpose=='maximum_compatibility' and self.max_gap!=0) or any(type(x) is not int or not 0<=x<=65536 for x in (self.precision_bonus_q16,self.cost_q16)):
            raise ValueError('explicit structural objective and bounded precision/cost utility')
    @property
    def intent_class(self):return 'exact_maximum' if self.purpose=='maximum_compatibility' else 'exact_interval' if self.max_gap==0 else 'bounded_interval'
    def evaluate(self,lower,upper,work,cap):
        valid=int(type(lower) is int and type(upper) is int and 0<=lower<=upper<=128)
        gap=upper-lower if valid else None
        exact=int(bool(valid and gap==0));accepted=int(bool(valid and gap<=self.max_gap))
        bonus=(self.precision_bonus_q16*Q_SCALE*(self.max_gap+1-gap))//(65536*(self.max_gap+1)) if accepted else 0
        value=accepted*Q_SCALE+bonus-(self.cost_q16*Q_SCALE*work)//(65536*cap)
        return valid,exact,accepted,value

@dataclass(frozen=True)
class StructuralShadowReceipt:
    epoch:int
    sequence:int
    group:str
    split:str
    intent_class:str
    purpose:str
    eligible:tuple
    champion:str
    challenger:str
    max_gap:int
    precision_bonus_q16:int
    cost_q16:int
    cap:int
    champion_lower:int|None
    champion_upper:int|None
    challenger_lower:int|None
    challenger_upper:int|None
    champion_valid:int
    challenger_valid:int
    champion_exact:int
    challenger_exact:int
    champion_accepted:int
    challenger_accepted:int
    champion_dispatch:int
    challenger_dispatch:int
    champion_build:int
    challenger_build:int
    champion_audit:int
    challenger_audit:int
    fee_per_arm:int
    champion_quality_utility:int
    challenger_quality_utility:int
    seal:str=''
    @property
    def champion_work(self):return self.champion_dispatch+self.fee_per_arm
    @property
    def challenger_work(self):return self.challenger_dispatch+self.fee_per_arm

@dataclass(frozen=True)
class StructuralShadowReview:
    recommendation:str
    eligible_for_review:bool
    phase:str
    reason:str
    # attempts, champ accepted, challenger accepted, valid pair, exact pair
    gate_counts:tuple=()
    held_counts:tuple=()
    gate_utility_gain:int=0
    held_utility_gain:int=0
    runtime_activation:bool=False

@dataclass(frozen=True)
class _StructuralArm:
    dispatch:int
    build:int=0
    audit:int=0
    lower:int|None=None
    upper:int|None=None
    qualified:bool=True # valid actual result shape, not necessarily certificate
    @property
    def work(self):return self.dispatch+FEEDBACK_FEE

class StructuralShadowFeedback(ShadowFeedback):
    """Fixed structural objective & challenger, same owner split lifecycle.

    No evidence shared with recursive shadow collector. Inherited methods
    only implement bounded manifest, HMAC, phase freeze/reset. No runtime hook.
    """
    def __init__(self,binding,owner_partitions,*,utility,challenger,champion=None,max_receipts=512,min_per_group=2,min_group_pairs=2,min_total_gain=1):
        if type(utility) is not StructuralUtility:raise ValueError('explicit caller structural utility required')
        eligible=ELIGIBLE[utility.purpose]
        if champion is None:champion=eligible[0]
        if champion not in eligible or challenger not in eligible or champion==challenger:raise ValueError('eligible distinct static structural comparators required')
        # For exact maximum, strongest certified champion cannot be replaced
        # by a witness-only algorithm; interval champion defaults to escrow.
        if utility.purpose=='maximum_compatibility' and champion!='independent_certificate':raise ValueError('exact optimum requires independent certificate champion')
        super().__init__(binding,owner_partitions,challenger='delta',utility_cost_q16=utility.cost_q16,max_receipts=max_receipts,min_per_group=min_per_group,min_group_pairs=min_group_pairs,min_total_gain=min_total_gain)
        self._utility_spec=utility;self._champion=champion;self._challenger=challenger
    @property
    def recommendation(self):return self._champion
    def _payload(self,r):return json.dumps(tuple(getattr(r,f.name) for f in fields(StructuralShadowReceipt) if f.name!='seal'),ensure_ascii=True,separators=(',',':')).encode()
    def audit_receipt(self,r):
        if type(r) is not StructuralShadowReceipt or r.epoch!=self._epoch or type(r.sequence) is not int or not 1<=r.sequence<=len(self._rows):return False
        if r!=self._rows[r.sequence-1]:return False
        return compare_digest(r.seal,self._mac(b'structural-receipt:',self._payload(r)))
    def _arm_structural(self,world,intent,cap,op):
        budget=cap-FEEDBACK_FEE;req=intent.request
        r=dispatch(world,replace(intent,solver=op),budget=budget,hkb_binding=self._binding,audit_mode='metered',build_mode='exact')
        if type(r) is not CognitiveResult or r.purpose!=intent.purpose or r.owner!=req.owner or r.context!=req.context or r.generation!=req.generation or world.version!=req.generation or r.execution_permitted or r.cost_scope!='pooled_exact_build_metered_audit' or type(r.work) is not GraphWork or type(r.charged) is not int or not 0<=r.charged<=budget:
            return _StructuralArm(budget,qualified=False)
        if any(type(getattr(r.work,f.name)) is not int or getattr(r.work,f.name)<0 for f in fields(GraphWork)) or r.charged!=r.work.total:return _StructuralArm(budget,qualified=False)
        b,a=r.work.graph_build_work,r.work.witness_audit_work
        def finish(l=None,u=None,ok=True):return _StructuralArm(r.charged,b,a,l,u,ok)
        # Legitimate bounded unresolved/refusal is zero quality, not an
        # omitted error. Early refusal without work is checked above and
        # cannot become a positive result.
        if r.status not in ('compatibility_interval','compatibility_witness'):
            return finish(ok=not r.independently_certified)
        if not (b>0 and a>0 and r.query_view is not None and r.query_view.complete):return finish(ok=False)
        if intent.purpose=='maximum_compatibility':
            if r.status!='compatibility_witness':return finish(ok=False)
            if not r.independently_certified:
                # Local witness or replayed search is NOT independent optimum.
                return finish()
            x=r.result;v=r.audit_receipt
            if op!='independent_certificate' or type(x) is not RootCertificateResult or v is None or not v.ok or not v.independently_certified or v.work!=a or not x.independently_certified or x.independent_upper!=len(x.search.witness) or r.view_verification is None or not r.view_verification.ok:return finish(ok=False)
            l=u=x.independent_upper
        else:
            if r.status!='compatibility_interval':return finish(ok=False)
            x=r.result;v=r.audit_receipt
            if op=='escrow_cover':
                if type(x) is not AuditedInterval or not x.ok or v is not x.audit or v.work!=a or x.result.lower!=v.lower or x.result.upper!=v.upper or r.view_verification is None or not r.view_verification.ok:return finish(ok=False)
                l,u=v.lower,v.upper
            elif op=='incremental_partition':
                if type(x) is not IncrementalIntervalStep or not x.ok or v is not x.audit or v.work!=a or r.view_verification is None or not r.view_verification.ok:return finish(ok=False)
                l,u=x.lower,x.upper
            else:
                if type(x) is not HybridIntervalRead or x.final is None or not x.final.ok or not x.final.final_verified or v is not x.final.audit or not v.ok or x.audit_work!=a or x.build_work!=b or x.verification_work<=0:return finish(ok=False)
                l,u=x.final.lower,x.final.upper
            if r.independently_certified!=(l==u):return finish(ok=False)
        if type(l) is not int or type(u) is not int or not 0<=l<=u<=128:return finish(ok=False)
        return finish(l,u)
    def observe(self,world,intent,*,cap):
        if type(cap) is not int or not 0<=cap<=MAX_WORK:raise ValueError('bounded per-arm cap')
        def refuse(reason,charged=0):return ShadowAttempt('refused',reason,charged)
        if cap<FEEDBACK_FEE:return refuse('feedback_budget')
        if self.phase=='sealed' or len(self._seen)>=self._max:return refuse('sealed_or_capacity')
        if type(intent) is not GraphIntent or intent.purpose!=self._utility_spec.purpose or intent.solver!=self._champion:return refuse('wrong_objective_or_champion')
        req=intent.request
        if type(req) is not GraphRequest or type(world) is not self._binding.map_type or not _binding_current(self._binding) or req.generation!=world.version or req.expected_scope_version!=world.scope_versions.get(req.context,''):return refuse('foreign_or_stale_generation')
        if not req.subjects or req.cue or req.active_zones or len(req.subjects)>8 or len(req.roles)>16 or req.depth>16:return refuse('direct_bounded_typed_request_required')
        vals=(req.owner,req.context,req.generation,req.expected_scope_version,*req.subjects,*req.roles)
        if any(type(x) is not str or len(x)>128 for x in vals):return refuse('request_shape')
        group=self._mac(b'owner:',req.owner.encode())
        if self._owners.get(group)!=self.phase:return refuse('foreign_owner_or_frozen_split')
        raw=(req.owner,req.context,req.generation,req.expected_scope_version,tuple(sorted(req.subjects)),tuple(sorted(req.roles)),req.depth)
        fingerprint=self._mac(b'structural-request:',json.dumps(raw,separators=(',',':')).encode())
        if fingerprint in self._seen:return refuse('replayed_request')
        a=self._arm_structural(world,intent,cap,self._champion);b=self._arm_structural(world,intent,cap,self._challenger)
        charged=a.work+b.work
        if charged>2*cap:raise AssertionError('structural shadow budget exceeded')
        if not a.qualified or not b.qualified or world.version!=req.generation:
            self._integrity_failed=True;return refuse('unqualified_public_result_integrity',charged)
        self._seen.add(fingerprint)
        spec=self._utility_spec;av,ae,aa,au=spec.evaluate(a.lower,a.upper,a.work,cap);bv,be,ba,bu=spec.evaluate(b.lower,b.upper,b.work,cap)
        r=StructuralShadowReceipt(self._epoch,len(self._rows)+1,group,self.phase,spec.intent_class,spec.purpose,ELIGIBLE[spec.purpose],self._champion,self._challenger,spec.max_gap,spec.precision_bonus_q16,spec.cost_q16,cap,a.lower,a.upper,b.lower,b.upper,av,bv,ae,be,aa,ba,a.dispatch,b.dispatch,a.build,b.build,a.audit,b.audit,FEEDBACK_FEE,au,bu)
        r=replace(r,seal=self._mac(b'structural-receipt:',self._payload(r)));self._rows.append(r)
        return ShadowAttempt('recorded','actual_paired_current_structural_outcome',charged,r)
    def _panel_structural(self,split):
        rr=self.frozen(split);groups={}
        def add(a,r):
            for i,z in enumerate((1,r.champion_accepted,r.challenger_accepted,r.champion_valid,r.challenger_valid,r.champion_exact,r.challenger_exact,r.challenger_quality_utility-r.champion_quality_utility)):a[i]+=z
        total=[0]*8
        for r in rr:
            if not self.audit_receipt(r):return False,(),0,'receipt_integrity'
            add(total,r)
            for k in (('owner',r.group),('cap',r.cap)):
                add(groups.setdefault(k,[0]*8),r)
        counts=tuple(total[:7]);gain=total[7]
        if any(a[0]<self._subgroup for a in groups.values()):return False,counts,gain,'under_supported_subgroup'
        if any(a[2]<a[1] or a[4]<a[3] or a[6]<a[5] or a[7]<0 for a in groups.values()):return False,counts,gain,'subgroup_regression'
        if not total[1] or not total[2]:return False,counts,gain,'no_accepted_quality_evidence'
        if gain<self._gain:return False,counts,gain,'nonpositive_utility'
        return True,counts,gain,'strict_gate_pass'
    def review(self):
        if self._integrity_failed:return StructuralShadowReview(self._champion,False,self.phase,'integrity_latch_requires_drift_reset')
        if self.phase!='sealed':return StructuralShadowReview(self._champion,False,self.phase,'all_disjoint_splits_must_be_frozen')
        a,ga,gu,gr=self._panel_structural('gate');b,ha,hu,hr=self._panel_structural('held')
        return StructuralShadowReview(self._champion,a and b,self.phase,gr+':'+hr,ga,ha,gu,hu)

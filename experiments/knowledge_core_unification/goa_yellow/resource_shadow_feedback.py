"""Resource-only shadow bridge for explicit structural GOA graph pairs.

Stock resource owner/cut authority is supplied by the existing ResourceLease
and its external trusted current owner join, never derived from HKB/cue or a
serialized quota. Fixture and external hint epochs cannot mix with stock.
No native action, state write or energy model.
"""
from dataclasses import dataclass, fields, replace
from hmac import compare_digest
import json
try:
    from .structural_shadow_feedback import (StructuralShadowFeedback,StructuralShadowReceipt,StructuralShadowReview,ELIGIBLE)
    from .shadow_feedback import ShadowAttempt,FEEDBACK_FEE
    from .cognitive_menu import GraphIntent,ResourceHint
    from .extraction import GraphRequest
    from .hkb_direct import _binding_current
    from .proofs import MAX_WORK
    from .stock_resource import (ResourceLease,ResourceTicket,ResourceRequest,ResourceQuota,bind_resource_request,STOCK_ORIGIN,FIXTURE_ORIGIN)
except ImportError:
    from structural_shadow_feedback import (StructuralShadowFeedback,StructuralShadowReceipt,StructuralShadowReview,ELIGIBLE)
    from shadow_feedback import ShadowAttempt,FEEDBACK_FEE
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import GraphIntent,ResourceHint
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import _binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import MAX_WORK
    from experiments.knowledge_core_unification.goa_yellow.stock_resource import (ResourceLease,ResourceTicket,ResourceRequest,ResourceQuota,bind_resource_request,STOCK_ORIGIN,FIXTURE_ORIGIN)

HINT_ORIGIN='external_resource_hint'
# Explicit conservative logical controller reservation, not measured physical
# chemistry acquisition/ATP cost. Reserve before applying zone availability.
LEASE_BASE_FEE=192
LEASE_ZONE_FEE=24
HINT_FEE=32

@dataclass(frozen=True)
class ResourceShadowReceipt(StructuralShadowReceipt):
    resource_origin:str=''
    resource_base:int=0
    effective_cap:int=0
    resource_fee_per_arm:int=0
    # No raw chemistry vectors, zone IDs, source pin, physical clock, owner
    # snapshot, lease/request or native objects are persisted. Opaque HMAC
    # binds the exact same-current receipts to the aggregate observation.
    resource_stamp:str=''

class ResourceShadowFeedback(StructuralShadowFeedback):
    """One fixed resource provenance class per disjoint holdout epoch.

    Structural-only because ResourceLease currently binds explicit GraphIntent,
    RelationIntent, NavigationIntent, not RecursiveIntent. Production stock
    requires external independently current HKB/source/native-owner/cut join
    and exclusive paused owner access; collector cannot authenticate that from
    arbitrary native Python objects or HKB labels. No default stock producer.
    """
    def __init__(self,binding,owner_partitions,*,utility,challenger,resource_origin,champion=None,max_receipts=512,min_per_group=2,min_group_pairs=2,min_total_gain=1):
        if resource_origin not in (STOCK_ORIGIN,FIXTURE_ORIGIN,HINT_ORIGIN):raise ValueError('explicit resource provenance class required')
        super().__init__(binding,owner_partitions,utility=utility,challenger=challenger,champion=champion,max_receipts=max_receipts,min_per_group=min_per_group,min_group_pairs=min_group_pairs,min_total_gain=min_total_gain)
        self._resource_origin=resource_origin
    def _payload(self,r):return json.dumps(tuple(getattr(r,f.name) for f in fields(ResourceShadowReceipt) if f.name!='seal'),ensure_ascii=True,separators=(',',':')).encode()
    def audit_receipt(self,r):
        if type(r) is not ResourceShadowReceipt or r.epoch!=self._epoch or type(r.sequence) is not int or not 1<=r.sequence<=len(self._rows):return False
        if r!=self._rows[r.sequence-1]:return False
        return compare_digest(r.seal,self._mac(b'resource-receipt:',self._payload(r)))
    def observe(self,world,intent,*,cap):
        """No accidental inherited unrestricted collection in resource epoch."""
        return ShadowAttempt('refused','explicit_resource_lease_or_hint_required',0)
    def _precheck(self,world,intent,cap):
        if type(cap) is not int or not 0<=cap<=MAX_WORK:raise ValueError('bounded per-arm cap')
        if self.phase=='sealed' or len(self._seen)>=self._max:return 'sealed_or_capacity',None,None
        if type(intent) is not GraphIntent or intent.purpose!=self._utility_spec.purpose or intent.solver!=self._champion:return 'wrong_objective_or_champion',None,None
        req=intent.request
        if type(req) is not GraphRequest or type(world) is not self._binding.map_type or not _binding_current(self._binding) or req.generation!=world.version or req.expected_scope_version!=world.scope_versions.get(req.context,''):return 'foreign_or_stale_generation',None,None
        if not req.subjects or req.cue or req.active_zones or len(req.subjects)>8 or len(req.roles)>16 or req.depth>16:return 'direct_bounded_typed_request_required',None,None
        vals=(req.owner,req.context,req.generation,req.expected_scope_version,*req.subjects,*req.roles)
        if any(type(x) is not str or len(x)>128 for x in vals):return 'request_shape',None,None
        group=self._mac(b'owner:',req.owner.encode())
        if self._owners.get(group)!=self.phase:return 'foreign_owner_or_frozen_split',None,None
        # Query uniqueness independent of resource-state/cap; do not allow
        # repeated same knowledge query to inflate a holdout by changing ATP.
        raw=(req.owner,req.context,req.generation,req.expected_scope_version,tuple(sorted(req.subjects)),tuple(sorted(req.roles)),req.depth)
        fp=self._mac(b'resource-request:',json.dumps(raw,separators=(',',':')).encode())
        if fp in self._seen:return 'replayed_request',None,None
        return '',group,fp
    def _record(self,world,intent,cap,group,fp,a,b,resource_base,effective,fee,stamp):
        charged=a.work+b.work+2*fee
        if charged>2*cap or a.work>effective or b.work>effective:raise AssertionError('resource shadow budget exceeded')
        if not a.qualified or not b.qualified or world.version!=intent.request.generation:
            self._integrity_failed=True;return ShadowAttempt('refused','unqualified_public_result_integrity',charged)
        spec=self._utility_spec
        # Resource acquisition reservation is included in each arm's utility
        # cost; normalize to the original caller cap, not hidden ATP units.
        av,ae,aa,au=spec.evaluate(a.lower,a.upper,a.work+fee,cap);bv,be,ba,bu=spec.evaluate(b.lower,b.upper,b.work+fee,cap)
        r=ResourceShadowReceipt(self._epoch,len(self._rows)+1,group,self.phase,spec.intent_class,spec.purpose,ELIGIBLE[spec.purpose],self._champion,self._challenger,spec.max_gap,spec.precision_bonus_q16,spec.cost_q16,cap,a.lower,a.upper,b.lower,b.upper,av,bv,ae,be,aa,ba,a.dispatch,b.dispatch,a.build,b.build,a.audit,b.audit,FEEDBACK_FEE+fee,au,bu,resource_origin=self._resource_origin,resource_base=resource_base,effective_cap=effective,resource_fee_per_arm=fee,resource_stamp=stamp)
        r=replace(r,seal=self._mac(b'resource-receipt:',self._payload(r)));self._rows.append(r);self._seen.add(fp)
        return ShadowAttempt('recorded','actual_paired_resource_capped_structural_outcome',charged,r)
    def observe_hint(self,world,intent,*,cap,hint):
        why,g,fp=self._precheck(world,intent,cap)
        if why:return ShadowAttempt('refused',why,0)
        if self._resource_origin!=HINT_ORIGIN or type(hint) is not ResourceHint:return ShadowAttempt('refused','external_hint_is_not_stock_authority',0)
        fee=HINT_FEE
        if cap<fee:return ShadowAttempt('refused','resource_control_budget',0)
        base=cap-fee
        try:
            effective=ResourceHint.limit(hint,base,intent.request.owner,world.version)
            if type(effective) is not int or not 0<=effective<=base:raise ValueError('invalid effective resource cap')
        except (ValueError,TypeError):return ShadowAttempt('refused','foreign_or_invalid_resource_hint',2*fee)
        if effective<FEEDBACK_FEE:return ShadowAttempt('refused','resource_budget_no_pair',2*fee)
        a=self._arm_structural(world,intent,effective,self._champion);b=self._arm_structural(world,intent,effective,self._challenger)
        stamp=self._mac(b'resource-hint:',json.dumps((hint.atp_q8,hint.ado_q8,base,effective),separators=(',',':')).encode())
        return self._record(world,intent,cap,g,fp,a,b,base,effective,fee,stamp)
    def observe_lease(self,world,intent,*,cap,lease,champion_request,challenger_request,source_pin,allow_fixture=False):
        """Issue both actual leases in same call; no caller quota/ticket reuse.

        The external owner/cut association must qualify BOTH exact intent
        fingerprints. Compare full observed physiology rather than Q8 alone;
        reverify both after dispatch before storing even zero-quality outcome.
        """
        why,g,fp=self._precheck(world,intent,cap)
        if why:return ShadowAttempt('refused',why,0)
        if self._resource_origin not in (STOCK_ORIGIN,FIXTURE_ORIGIN) or type(lease) is not ResourceLease or type(champion_request) is not ResourceRequest or type(challenger_request) is not ResourceRequest:return ShadowAttempt('refused','current_resource_lease_required',0)
        if self._resource_origin==FIXTURE_ORIGIN and allow_fixture is not True:return ShadowAttempt('refused','explicit_fixture_mode_required',0)
        r=champion_request;s=challenger_request
        if (r.snapshot!=s.snapshot or r.source_pin!=s.source_pin or r.source_pin!=source_pin or r.zones!=s.zones):return ShadowAttempt('refused','different_resource_owner_cut_or_source',0)
        if r.snapshot.generation!=world.version or r.snapshot.scope_version!=world.scope_versions.get(r.snapshot.context,''):return ShadowAttempt('refused','foreign_or_stale_resource_cut',0)
        try:
            if r!=bind_resource_request(intent,snapshot=r.snapshot,source_pin=source_pin,zones=r.zones) or s!=bind_resource_request(replace(intent,solver=self._challenger),snapshot=s.snapshot,source_pin=source_pin,zones=s.zones):return ShadowAttempt('refused','foreign_resource_intent',0)
        except (ValueError,TypeError):return ShadowAttempt('refused','foreign_resource_intent',0)
        fee=LEASE_BASE_FEE+LEASE_ZONE_FEE*len(r.zones)
        if cap<fee:return ShadowAttempt('refused','resource_control_budget',0)
        base=cap-fee;a=b=None
        def refuse(reason,integrity=False):
            if integrity:self._integrity_failed=True
            charged=2*fee+(a.work if a is not None else 0)+(b.work if b is not None else 0)
            if charged>2*cap:raise AssertionError('resource refusal budget exceeded')
            return ShadowAttempt('refused',reason,charged)
        try:
            t1=lease.issue(r);q1=lease.consume(t1,base)
            t2=lease.issue(s);q2=lease.consume(t2,base)
            if (type(q1) is not ResourceQuota or type(q2) is not ResourceQuota or q1.origin!=self._resource_origin or q2.origin!=self._resource_origin or q1.request!=r or q2.request!=s or q1.base_budget!=base or q2.base_budget!=base):return refuse('unqualified_resource_origin_or_quota')
            if t1.observation!=t2.observation or (q1.effective_budget,q1.atp_q8,q1.ado_q8,q1.zone_caps)!=(q2.effective_budget,q2.atp_q8,q2.ado_q8,q2.zone_caps):return refuse('resource_state_moved_between_arms',True)
            effective=q1.effective_budget
            if type(effective) is not int or not 0<=effective<=base:return refuse('invalid_effective_cap',True)
            # Exact current recapture before invoking either graph operator.
            lease.verify_after(t1,q1.receipt_sha);lease.verify_after(t2,q2.receipt_sha)
            if effective<FEEDBACK_FEE:return refuse('resource_budget_no_pair')
            a=self._arm_structural(world,intent,effective,self._champion)
            # Verify cut did not move between actual arms, then again after.
            lease.verify_after(t1,q1.receipt_sha);lease.verify_after(t2,q2.receipt_sha)
            b=self._arm_structural(world,intent,effective,self._challenger)
            lease.verify_after(t1,q1.receipt_sha);lease.verify_after(t2,q2.receipt_sha)
            if world.version!=r.snapshot.generation:return refuse('snapshot_changed',True)
            stamp=self._mac(b'resource-lease:',json.dumps((q1.receipt_sha,q2.receipt_sha,base,effective),separators=(',',':')).encode())
            return self._record(world,intent,cap,g,fp,a,b,base,effective,fee,stamp)
        except (ValueError,TypeError,AttributeError):
            return refuse('resource_lease_refused_or_changed',a is not None or b is not None)
        finally:lease.close()
    def _panel_structural(self,split):
        # Parent checks owner/cap subgroup; add actual effective cap cohort
        # so a cheap/high-resource win cannot hide a low-resource regression.
        ok,counts,gain,reason=super()._panel_structural(split)
        if not ok:return ok,counts,gain,reason
        groups={}
        for r in self.frozen(split):
            k=(r.cap,r.effective_cap);a=groups.setdefault(k,[0]*8)
            for i,z in enumerate((1,r.champion_accepted,r.challenger_accepted,r.champion_valid,r.challenger_valid,r.champion_exact,r.challenger_exact,r.challenger_quality_utility-r.champion_quality_utility)):a[i]+=z
        if any(a[0]<self._subgroup for a in groups.values()):return False,counts,gain,'under_supported_resource_subgroup'
        if any(a[2]<a[1] or a[4]<a[3] or a[6]<a[5] or a[7]<0 for a in groups.values()):return False,counts,gain,'resource_subgroup_regression'
        return ok,counts,gain,reason

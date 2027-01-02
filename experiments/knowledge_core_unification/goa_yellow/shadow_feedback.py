"""Bounded detached shadow feedback for exact recursive GOA intent only.

No caller-supplied outcome/reward ingestion, facts, identity inference,
learning activation or cross-Map authority. Trusted same-process integrator
owns the manifest, binding, and collector. HMAC detects modified/imported
receipts; not a sandbox against hostile Python code with process memory.
"""
from __future__ import annotations
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from hmac import new as hmac_new, compare_digest
from secrets import token_bytes
import json
try:
    from .cognitive_menu import RecursiveIntent, CognitiveResult, dispatch
    from .recursive_portfolio import classify_recursive
    from .recursive_reasoning import RecursiveBudget
    from .law_catalog import CatalogPin,CatalogBudget,caller_catalog_pin
    from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
    from .proofs import Query,MAX_WORK
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import RecursiveIntent,CognitiveResult,dispatch
    from experiments.knowledge_core_unification.goa_yellow.recursive_portfolio import classify_recursive
    from experiments.knowledge_core_unification.goa_yellow.recursive_reasoning import RecursiveBudget
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogPin,CatalogBudget,caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query,MAX_WORK

SPLITS=('fit','cal','gate','held')
CHAMPION='static_portfolio'
OPS={'delta':'generic','linear_specialized':'narrow','regular_right':'right_regular','regular_left_global':'left_global'}
# Declared logical accounting units for fixed bounded feedback operations;
# not CPU cycles, wall time or physiological energy. Exact GOA receipts
# separately retained as scalar components. No result traversal for scoring.
FEEDBACK_FEE=192
Q_SCALE=1_000_000

@dataclass(frozen=True)
class ShadowReceipt:
    epoch:int
    sequence:int
    group:str
    split:str
    intent_class:str
    grammar:str
    eligible:tuple[str,...]
    champion:str
    challenger:str
    cap:int
    champion_certified:int
    challenger_certified:int
    champion_pin:int
    challenger_pin:int
    champion_admission:int
    challenger_admission:int
    champion_dispatch:int
    challenger_dispatch:int
    fee_per_arm:int
    champion_quality_utility:int
    challenger_quality_utility:int
    seal:str=''
    @property
    def champion_work(self):return self.champion_pin+self.champion_admission+self.champion_dispatch+self.fee_per_arm
    @property
    def challenger_work(self):return self.challenger_pin+self.challenger_admission+self.challenger_dispatch+self.fee_per_arm

@dataclass(frozen=True)
class ShadowAttempt:
    status:str
    reason:str
    charged:int
    receipt:ShadowReceipt|None=None
    # No actual result/value exposure; caller already owns query and may run
    # its normal GOA separately. No execution/write permission from feedback.
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class ShadowReview:
    recommendation:str
    eligible_for_review:bool
    phase:str
    reason:str
    gate_counts:tuple[int,int,int]=(0,0,0)
    held_counts:tuple[int,int,int]=(0,0,0)
    gate_utility_gain:int=0
    held_utility_gain:int=0
    runtime_activation:bool=False

@dataclass(frozen=True)
class _Arm:
    pin:int=0
    admission:int=0
    dispatch:int=0
    certified:int=0
    grammar:str=''
    eligible:tuple=()
    status:str='refused'
    @property
    def charged(self):return self.pin+self.admission+self.dispatch+FEEDBACK_FEE

class ShadowFeedback:
    """One fixed challenger, declared utility and owner split manifest per epoch.

    Owner names are trusted integrator assignments, *not* authenticated by HKB
    caller pins. Manifest names are HMACed and not retained. Owners cannot move
    splits within a live epoch. Fresh epoch resets all train/holdout evidence
    and key; no prior activation. Every receipt arises from two actual current
    public dispatches, independently certified where successful.
    """
    def __init__(self,binding,owner_partitions,*,challenger,utility_cost_q16=6554,max_receipts=512,min_per_group=2,min_group_pairs=2,min_total_gain=1):
        if type(binding) is not HKBReadBinding or binding.source_sha256!=PINNED_CORE_SHA256 or not _binding_current(binding):raise ValueError('actual pinned current HKB binding required')
        if challenger not in OPS or type(utility_cost_q16) is not int or not 0<=utility_cost_q16<=65536:raise ValueError('fixed supported challenger and utility required')
        if any(type(x) is not int for x in (max_receipts,min_per_group,min_group_pairs,min_total_gain)) or not 8<=max_receipts<=4096 or not 1<=min_per_group<=32 or not 1<=min_group_pairs<=64 or not 1<=min_total_gain<=max_receipts:raise ValueError('explicit bounded review limits')
        self._binding=binding;self._challenger=challenger;self._lambda=utility_cost_q16;self._max=max_receipts;self._min=min_per_group;self._subgroup=min_group_pairs;self._gain=min_total_gain
        self._epoch=0;self._reset(owner_partitions)
    def _mac(self,label,payload):
        return hmac_new(self._key,label+payload,sha256).hexdigest()
    def _reset(self,manifest):
        # Trusted mapping from authenticated external owner namespace. Exact
        # HKB map itself contains no authenticated owner; record limitation.
        if type(manifest) is not dict or not 8<=len(manifest)<=128 or any(type(a) is not str or not 1<=len(a)<=128 or b not in SPLITS for a,b in manifest.items()):raise ValueError('bounded owner holdout manifest')
        if any(sum(v==s for v in manifest.values())<2 for s in SPLITS):raise ValueError('two independent owner groups per split minimum')
        if len(manifest)*self._min>self._max:raise ValueError('manifest exceeds receipt capacity')
        key=token_bytes(32)
        owners={hmac_new(key,b'owner:'+a.encode(),sha256).hexdigest():s for a,s in manifest.items()}
        self._key=key;self._owners=owners;self._epoch+=1;self._rows=[];self._seen=set();self._phase=0;self._frozen=[];self._integrity_failed=False
    @property
    def phase(self):return SPLITS[self._phase] if self._phase<len(SPLITS) else 'sealed'
    @property
    def recommendation(self):return CHAMPION # never automatic activation
    def drift_reset(self,owner_partitions):
        """Explicit trusted integrator drift event; discard all old evidence."""
        self._reset(owner_partitions)
    def _payload(self,r):
        return json.dumps(tuple(getattr(r,f.name) for f in fields(ShadowReceipt) if f.name!='seal'),ensure_ascii=True,separators=(',',':')).encode()
    def _utility(self,q,work,cap):
        return q*Q_SCALE-(self._lambda*Q_SCALE*work)//(65536*cap)
    def audit_receipt(self,r):
        """Authenticity check only. No import/replay/append API exists."""
        if type(r) is not ShadowReceipt or r.epoch!=self._epoch or type(r.sequence) is not int or not 1<=r.sequence<=len(self._rows):return False
        # Membership comparison rejects altered shape before serializing it.
        original=self._rows[r.sequence-1]
        if r!=original:return False
        return compare_digest(r.seal,self._mac(b'receipt:',self._payload(r)))
    def frozen(self,split):
        if split not in self._frozen:raise ValueError('not frozen')
        return tuple(r for r in self._rows if r.split==split)
    def freeze(self):
        """Sequential split seal; future queries from prior owner split refuse."""
        if self.phase=='sealed':return False
        phase=self.phase
        counts={g:0 for g,s in self._owners.items() if s==phase}
        for r in self._rows:
            if r.split==phase:counts[r.group]+=1
        if min(counts.values(),default=0)<self._min:return False
        self._frozen.append(phase);self._phase+=1;return True
    def _arm(self,world,intent,cap,op):
        # Separate actual pin creation and exact relevant grammar eligibility
        # for each arm (equal caps, no common-work accounting ambiguity).
        room=cap-FEEDBACK_FEE
        if room<=0:return _Arm(status='budget')
        p=intent.pin;pin_cap=min(room//3,MAX_WORK)
        try:issued,pc=caller_catalog_pin(self._binding,world,intent.laws,owner=p.owner,context=p.context,budget=replace(CatalogBudget(),max_work_units=pin_cap))
        except (ValueError,TypeError,AttributeError):
            # Pin helper doesn't return failed-work receipt. Conservatively
            # debit the entire attempted pin cap, NO training observation.
            return _Arm(pin=pin_cap,status='pin_deferred_unmetered_refusal')
        if issued!=p:return _Arm(pin=pc,status='foreign_catalog_pin')
        admission=classify_recursive(self._binding,world,issued,intent.query,intent.laws,budget=replace(RecursiveBudget(),max_work_units=min(room-pc,RecursiveBudget().max_work_units)))
        eligible=tuple(x for x,m in OPS.items() if m in admission.eligible)
        if admission.status!='admitted' or self._challenger not in eligible:return _Arm(pc,admission.work,grammar=admission.kind,eligible=eligible,status='not_eligible')
        available=room-pc-admission.work
        if available<0:raise AssertionError('admission budget exceeded')
        r=dispatch(world,replace(intent,pin=issued,operator=op),budget=available,hkb_binding=self._binding)
        if type(r) is not CognitiveResult or r.purpose!='recursive_conditional_relation' or r.owner!=p.owner or r.generation!=p.generation or r.context!=p.context or r.cost_scope!='pooled_declared' or r.execution_permitted or type(r.charged) is not int or not 0<=r.charged<=available or world.version!=p.generation:return _Arm(pc,admission.work,available,grammar=admission.kind,eligible=eligible,status='bad_public_result_no_feedback')
        # The public dispatcher only returns nested exact result after its
        # own full independently verified closure. Never trust a caller's
        # `.complete` flag: r is returned directly by known module function.
        a=r.result
        if a is None:return _Arm(pc,admission.work,r.charged,grammar=admission.kind,eligible=eligible,status='bad_public_result_no_feedback')
        if a.execution_permitted or a.write_permitted or a.work!=r.charged or a.read_work+a.verification_work!=a.work:return _Arm(pc,admission.work,r.charged,grammar=admission.kind,eligible=eligible,status='bad_public_result_no_feedback')
        cert=int(a.complete and a.result is not None and a.verification_work>0 and a.status in ('fact','conditional_derived','unknown'))
        if (a.complete and not cert) or (not a.complete and a.result is not None):return _Arm(pc,admission.work,r.charged,grammar=admission.kind,eligible=eligible,status='bad_public_result_no_feedback')
        return _Arm(pc,admission.work,r.charged,cert,admission.kind,eligible,'observed')
    def observe(self,world,intent,*,cap):
        """Actual paired shadow dispatch, *not* outcome ingestion.

        cap applies identically to each arm; total charged<=2*cap. No
        training record for malformed/stale/wrong intent/grammar-ineligible
        or unmetered pin failure. Certified quality zero when legitimate
        exact solver's independent certificate does not fit its budget.
        """
        if type(cap) is not int or not 0<=cap<=MAX_WORK:raise ValueError('bounded per-arm cap')
        def refuse(reason,charged=0):return ShadowAttempt('refused',reason,charged)
        if cap<FEEDBACK_FEE:return refuse('feedback_budget')
        if self.phase=='sealed' or len(self._seen)>=self._max:return refuse('sealed_or_capacity')
        if type(intent) is not RecursiveIntent or intent.operator!=CHAMPION:return refuse('wrong_objective_or_champion')
        p=intent.pin
        if type(world) is not self._binding.map_type or not _binding_current(self._binding) or type(p) is not CatalogPin or not isinstance(intent.query,Query) or p.generation!=world.version or p.scope_version!=world.scope_versions.get(p.context,''):return refuse('foreign_or_stale_generation')
        if type(p.owner) is not str or not 1<=len(p.owner)<=128:return refuse('unknown_owner')
        group=self._mac(b'owner:',p.owner.encode())
        if self._owners.get(group)!=self.phase:return refuse('foreign_owner_or_frozen_split')
        # Opaque exact request digest for replay detection only, not features.
        # Scope/generation/query values are never retained in plaintext.
        # Bound encoding before constructing bytes; private HMAC noninvertible
        # under trusted key, no raw strings in stored training receipts.
        raw=(p.owner,p.context,p.generation,p.scope_version,p.catalog_digest,intent.query.subject,intent.query.predicate)
        if any(type(x) is not str or len(x)>256 for x in raw):return refuse('request_shape')
        fingerprint=self._mac(b'request:',json.dumps(raw,separators=(',',':')).encode())
        if fingerprint in self._seen:return refuse('replayed_request')
        a=self._arm(world,intent,cap,CHAMPION);b=self._arm(world,intent,cap,self._challenger)
        charged=a.charged+b.charged
        if charged>2*cap:raise AssertionError('shadow pooled cap exceeded')
        if a.status!='observed' or b.status!='observed' or a.grammar!=b.grammar or a.eligible!=b.eligible:
            # Eligible actual outcome that cannot be trusted is not silently
            # dropped from a potential passing panel; latch review veto.
            if 'bad_public_result_no_feedback' in (a.status,b.status) or a.status!=b.status or a.grammar!=b.grammar or a.eligible!=b.eligible:self._integrity_failed=True
            return refuse('unqualified_pair:'+a.status+':'+b.status,charged)
        if world.version!=p.generation:
            self._integrity_failed=True;return refuse('snapshot_changed',charged)
        r=ShadowReceipt(self._epoch,len(self._rows)+1,group,self.phase,'exact_recursive_closure',a.grammar,a.eligible,CHAMPION,self._challenger,cap,a.certified,b.certified,a.pin,b.pin,a.admission,b.admission,a.dispatch,b.dispatch,FEEDBACK_FEE,self._utility(a.certified,a.charged,cap),self._utility(b.certified,b.charged,cap))
        r=replace(r,seal=self._mac(b'receipt:',self._payload(r)))
        self._rows.append(r);self._seen.add(fingerprint)
        return ShadowAttempt('recorded','actual_paired_current_certified_outcome',charged,r)
    def _panel(self,split):
        rr=self.frozen(split);groups={}
        for r in rr:
            if not self.audit_receipt(r):return False,(0,0,0),0,'receipt_integrity'
            # Every observed owner, declared grammar and exact budget cohort
            # must have enough sample support and no coverage or utility loss.
            for k in (('owner',r.group),('grammar',r.grammar),('cap',r.cap),('grammar_cap',r.grammar,r.cap)):
                a=groups.setdefault(k,[0,0,0,0]);a[0]+=1;a[1]+=r.champion_certified;a[2]+=r.challenger_certified;a[3]+=r.challenger_quality_utility-r.champion_quality_utility
        counts=(len(rr),sum(r.champion_certified for r in rr),sum(r.challenger_certified for r in rr));gain=sum(r.challenger_quality_utility-r.champion_quality_utility for r in rr)
        if any(x[0]<self._subgroup for x in groups.values()):return False,counts,gain,'under_supported_subgroup'
        if any(x[2]<x[1] or x[3]<0 for x in groups.values()):return False,counts,gain,'subgroup_regression'
        if counts[1]==0 or counts[2]==0:return False,counts,gain,'no_certified_quality_evidence'
        if gain<self._gain:return False,counts,gain,'nonpositive_utility'
        return True,counts,gain,'strict_gate_pass'
    def review(self):
        if self._integrity_failed:return ShadowReview(CHAMPION,False,self.phase,'integrity_latch_requires_drift_reset')
        if self.phase!='sealed':return ShadowReview(CHAMPION,False,self.phase,'all_disjoint_splits_must_be_frozen')
        a,ga,gu,gr=self._panel('gate');b,ha,hu,hr=self._panel('held')
        return ShadowReview(CHAMPION,a and b,self.phase,gr+':'+hr,ga,ha,gu,hu)

"""Detached sampled parity diagnostics for future native source-only trial.

Only actual already-open receiver snapshots from N46 are observed. Nothing
is scheduled, acquired, dosed, trained or decoded. Every absent independent
physical/source/clock/retention prerequisite remains an explicit blocker.
"""
from dataclasses import dataclass,asdict,field
from hashlib import sha256
from weakref import WeakKeyDictionary
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from ..goa_orange_observer_preflight.observer import inspect_current_observer,_receiver
from ziwago.memory import native_knowledge_port as port,native_role_resonance as rr
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory.native_knowledge_core import digest
from .state_pins import RegisteredWeightPin,RuntimeExportPin,registered_weight_pin,runtime_export_pin


def require(ok,message):
    if not ok:raise ValueError(message)


def _seal(x):return sha256(encode(x)).hexdigest()


def _clocks(owner):
    chem=getattr(getattr(owner,'chemistry',None),'tick',None)
    cortex=getattr(owner.moe_cortex,'global_clock_tick',None)
    return tuple(v if type(v)is int and v>=0 else None for v in (chem,cortex))


def _controller_pin(bank):
    # Separate persistent ZAP controller values from current C/page carrier,
    # AND from the actual incoming per-window Activation (N46 zap.plan_pin).
    arrays=(bank._weights,bank._bias,bank._trace,bank._gain)
    shapes=((bank.zones,70),(bank.zones,),(bank.zones,),(bank.zones,))
    if any(type(v)is not np.ndarray or v.dtype!=np.dtype('<f4')or v.shape!=shape for v,shape in zip(arrays,shapes,strict=True)):return None
    if sum(v.nbytes for v in arrays)>1<<20 or any(not np.isfinite(v).all()for v in arrays):return None
    return _seal(dict(version='goa.native-ZAP-controller-values.v1',zones=bank.zones,
        min_energy=bank.min_energy,weights=digest(bank._weights),bias=digest(bank._bias),trace=digest(bank._trace),gain=digest(bank._gain)))


@dataclass(frozen=True,eq=False)
class ObservationSample:
    observer:object
    registered_weights:RegisteredWeightPin
    runtime_export:RuntimeExportPin
    chemistry_tick_label:int|None
    cortex_tick_label:int|None
    controller_values_sha:str|None
    native_session_label:int|None # opaque caller-local instance label, NOT a clock
    external_journal_length:int
    diagnostic_sha:str
    clock_incarnation:None=field(default=None,init=False)
    native_role_lease:None=field(default=None,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class Match:
    field:str
    result:str
    coverage:str


@dataclass(frozen=True)
class ComparativeObservation:
    status:str
    checks:tuple
    missing:tuple
    current_cut_requalified:bool=field(default=False,init=False)
    complete_runtime_equivalence:bool=field(default=False,init=False)
    complete_weight_equivalence:bool=field(default=False,init=False)
    physical_clock_authenticated:bool=field(default=False,init=False)
    old_skill_current_positive:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    matched_nonzero_dose:bool=field(default=False,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)


_REQUIRED=(
    'independent_current_HKB_to_native_original_acquisition_and_per_role_source_association',
    'external_owner_wide_authenticated_clock_incarnation_and_monotonic_cut_restore_lineage',
    'independently_current_distinct_correct_nonempty_old_answers_earned_EOS_and_unrelated_retention',
    'full_frozen_parent_export_plus_verified_excluded_runtime_source_and_environment_continuity',
    'actual_same_native_BPE_CA3_and_per_lane_base_afferent_bytes_not_advisory_cue',
    'actual_common_role_time_zone_energy_and_matched_nonzero_correct_wrong_source_dose_sham',
    'post_trial_old_skill_retention_and_actual_physical_frame_receipts',
    'independent_current_Wave42_native_source_review',
)


def _match(name,a,b,coverage):
    return Match(name,'unavailable'if a is None or b is None else 'sampled_equal'if a==b else 'sampled_different',coverage)


def _sample_sha(observer,weight,runtime,clocks,controller,session_label,journal):
    # N46 itself binds current external+native metadata. Also include entire
    # detached observation to guard consumer changes to a recorded sample.
    return _seal(dict(version='goa.native-comparability-sample.v1',observer=asdict(observer),registered=asdict(weight),
        runtime=asdict(runtime),clocks=clocks,controller=controller,session_label=session_label,journal=journal))


class ObservationComparison:
    """Caller-local bounded samples tied to original owner/bank/view/body.

    Samples from distinct caller-owned stock scopes can be compared only as
    recorded, not resurrected as current cuts. No archive/snapshot import or
    external callback asserting old-skill or active-dosing eligibility.
    """
    def __init__(self,body,receiver,*,max_samples=8):
        require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit original owner/body/receiver required')
        require(type(max_samples)is int and 2<=max_samples<=32,'bounded observation sample inventory')
        receiver.view._guard(receiver.owner,receiver.bank)
        self._body=body;self._body_owner=body._owner;self._receiver=receiver;self._owner=receiver.owner;self._bank=receiver.bank;self._view=receiver.view
        self._issuer=receiver.view._issuer;self._max=max_samples;self._issued={};self._session_labels=WeakKeyDictionary();self._next_label=0;self._active=True;self._busy=False

    def _guard(self):
        r=self._receiver
        require(self._active and self._body._owner is self._body_owner and r.owner is self._owner and r.bank is self._bank and r.view is self._view and r.view._issuer is self._issuer,'foreign or closed comparison scope')
        r.view._guard(r.owner,r.bank)

    def close(self):
        require(not self._busy,'active comparison scope');self._active=False;self._issued.clear();self._session_labels.clear()

    def capture(self,*,namespace,plans,wire,exact_runtime=False,max_weight_bytes=16<<20,max_reads=4096):
        self._guard();require(not self._busy and len(self._issued)<self._max,'active or full sample inventory')
        require(type(exact_runtime)is bool and type(max_weight_bytes)is int and 0<=max_weight_bytes<=256<<20,'explicit bounded fingerprint policy')
        self._busy=True
        try:return self._capture(namespace,plans,wire,exact_runtime,max_weight_bytes,max_reads)
        finally:self._busy=False

    def _capture(self,namespace,plans,wire,exact_runtime,max_weight_bytes,max_reads):
        body,r=self._body,self._receiver;s=port._SESSION.get();binding=rr._BIND.get();w=port._WINDOW.get();journal=len(body._journal);clocks=_clocks(r.owner)
        out=inspect_current_observer(body,namespace=namespace,plans=plans,wire=wire,receiver=r,max_reads=max_reads)
        # Never scan or fingerprint an incompatible / active-mode / missing
        # receiver merely to turn its status into a positive sample.
        useful=out.native is not None and out.status in ('native_observe_metadata_only','source_only_or_unaddressed_observer') and out.native.mode=='observe'
        if useful:
            controller=_controller_pin(r.bank)
            weights=registered_weight_pin(r.owner,max_bytes=max_weight_bytes)
            full=runtime_export_pin(r.owner,requested=exact_runtime)
            status,native,_=_receiver(r)
            require(status==out.status and native==out.native and _controller_pin(r.bank)==controller,'actual incoming metadata changed during state fingerprint')
            if full.tick_label is not None:require(full.tick_label==clocks[0],'runtime export clock label changed')
        else:
            controller=None;weights=RegisteredWeightPin('unavailable_no_qualified_observer',(),0,max_weight_bytes,None)
            full=RuntimeExportPin('unavailable_no_qualified_observer',None,None,None)
        self._guard()
        require(port._SESSION.get()is s and rr._BIND.get()is binding and port._WINDOW.get()is w and
                len(body._journal)==journal and _clocks(r.owner)==clocks,'owner/call/source changed during observation sample')
        label=None
        if useful:
            if s not in self._session_labels:self._next_label+=1;self._session_labels[s]=self._next_label
            label=self._session_labels[s]
        seal=_sample_sha(out,weights,full,clocks,controller,label,journal)
        row=ObservationSample(out,weights,full,*clocks,controller,label,journal,seal)
        self._issued[row]=seal;return row

    def _check(self,row):
        require(type(row)is ObservationSample and row in self._issued,'foreign or unissued observation sample')
        sha=_sample_sha(row.observer,row.registered_weights,row.runtime_export,(row.chemistry_tick_label,row.cortex_tick_label),row.controller_values_sha,row.native_session_label,row.external_journal_length)
        require(row.diagnostic_sha==sha==self._issued[row],'altered observation sample')

    def compare(self,left,right):
        self._guard();self._check(left);self._check(right);require(left is not right,'two distinct recorded observations required')
        a,b=left.observer,right.observer;na,nb=a.native,b.native
        def f(n,key):return None if n is None else getattr(n,key)
        def z(n,key):return None if n is None or n.zap is None else getattr(n.zap,key)
        checks=[
            _match('external_advisory',a.advisory_sha,b.advisory_sha,'exact reissued G94 wire at capture, no live source join'),
            _match('external_declared_role_scope_identity',a.external_declared if a.advisory_sha is not None else None,b.external_declared if b.advisory_sha is not None else None,'explicit typed query declarations only'),
            _match('external_actual_source_proofs',(a.external_proofs or None)if a.advisory_sha is not None else None,(b.external_proofs or None)if b.advisory_sha is not None else None,'current at each capture, no native association'),
            _match('stock_session_instance',left.native_session_label,right.native_session_label,'caller-local observed stock session object label, not a physical clock or source lease'),
            _match('native_C64',f(na,'native_c_fingerprint'),f(nb,'native_c_fingerprint'),'actual stock typed carrier, source difference may be intended variable'),
            _match('native_bank',f(na,'bank_fingerprint'),f(nb,'bank_fingerprint'),'stock bank data fingerprint, not original physical owner or clock'),
            _match('native_role_records',f(na,'role_records')or None,f(nb,'role_records')or None,'page-revision roles, no authenticated original per-role acquisition'),
            _match('native_context_epoch',f(na,'native_context_epoch'),f(nb,'native_context_epoch'),'ephemeral context, not physical clock'),
            _match('ZAP_controller_values',left.controller_values_sha,right.controller_values_sha,'actual persistent controller arrays, separate from C and window plan'),
            _match('ZAP_incoming_plan',z(na,'plan_pin'),z(nb,'plan_pin'),'actual incoming Activation only, not delivered dose'),
            _match('incoming_CA3',z(na,'ca3_sha'),z(nb,'ca3_sha'),'actual stock window input hash, no full BPE/per-lane base afferent proof'),
            _match('incoming_role_order',z(na,'role_order'),z(nb,'role_order'),'actual planned lanes and weights, no physical deliveries'),
            _match('chemistry_tick_label',left.chemistry_tick_label,right.chemistry_tick_label,'sampled local numeric label, not physical clock identity'),
            _match('cortex_tick_label',left.cortex_tick_label,right.cortex_tick_label,'sampled local numeric label, not physical clock identity'),
            _match('registered_weight_values',left.registered_weights.weight_sha,right.registered_weights.weight_sha,'registered trainer owner weights only; no full weight or state equality'),
            _match('canonical_runtime_export',(left.runtime_export.export_version,left.runtime_export.runtime_sha)if left.runtime_export.runtime_sha is not None else None,(right.runtime_export.export_version,right.runtime_export.runtime_sha)if right.runtime_export.runtime_sha is not None else None,'stock canonical export only; explicit exclusions and no live clock authentication'),
        ]
        missing=list(_REQUIRED)
        if any(c.result=='sampled_different'for c in checks):missing.append('observed_metadata_or_state_difference_requires_explicit_causal_arm_design')
        if left.runtime_export.runtime_sha is None or right.runtime_export.runtime_sha is None:missing.append('full_canonical_runtime_export_missing')
        if left.registered_weights.weight_sha is None or right.registered_weights.weight_sha is None:missing.append('bounded_registered_weight_fingerprint_missing')
        if left.controller_values_sha is None or right.controller_values_sha is None:missing.append('bounded_ZAP_controller_values_missing')
        if na is None or nb is None or not na.role_records or not nb.role_records:missing.append('actual_current_acquired_role_lane_inventory_missing')
        if na is None or nb is None or na.zap is None or nb.zap is None:missing.append('actual_incoming_window_activation_and_CA3_missing')
        if any(x.external_journal_length!=len(self._body._journal)for x in (left,right)):missing.append('external_owner_journal_moved_since_sample_capture_again')
        if any(n is None or n.bank_fingerprint!=self._bank.fingerprint()or n.native_context_epoch not in (None,self._view._epoch)for n in (na,nb)):
            missing.append('native_receiver_cut_unavailable_or_moved_capture_again')
        return ComparativeObservation('native_trial_not_comparable_qualified_evidence_missing',tuple(checks),tuple(missing))

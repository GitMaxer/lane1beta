"""BLUE research integration boundary, not a new native kernel.

Delegates the one-owner native source-cue path unchanged to exact V23/G11.
V25/V28 observed property state and V29 supplied virtual slots are independent
research sidecars. No property/identity descriptor, inferred counterpart,
role-axis, output ID or external phase ever enters native q/W/teacher API.
Default off. Full raw native parity still FAIL; research use is not release.
"""
from __future__ import annotations
import asyncio,contextlib,copy,hashlib,json,os,threading
from dataclasses import dataclass,asdict
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
MATRIX=HERE/'BLUE_FACADE_EVIDENCE_MATRIX.json';MATRIX_SHA='47d1cfe388b5c4d36a7c78a7ef5af87b7408873f728e24872991a1db58db30e6'
NATIVE_MODE='g11_source_cue_research';PROPERTY_MODE='v28_observed_detached';ACK='V23_RAW_PARITY_FAIL_OBSERVED_AT_ONLY_NO_RELEASE_WAIVER'

def check(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def task():
    try:return asyncio.current_task()
    except RuntimeError:return None
def execution():return os.getpid(),threading.get_ident(),task()

class Evidence:
    """Immutable experiment evidence; no mutable qualification booleans from
    caller and no interpretation which drops `observed_at` from raw owner.
    Updating any scientific qualification requires a new reviewed matrix/code.
    """
    def __init__(self):
        blob=MATRIX.read_bytes();check(sha(blob)==MATRIX_SHA,'exact frozen BLUE evidence matrix');d=json.loads(blob);check(d['schema']=='blue_research_facade.evidence.v1'and d['release_permitted']is False and d['allowed_native_research_mode']==NATIVE_MODE,'fixed research-only evidence schema')
        for rel,want in d['source_and_evidence_sha256'].items():
            p=(ROOT/rel).resolve();check(p.is_relative_to(ROOT.resolve())and p.is_file()and sha(p.read_bytes())==want,'exact pinned evidence or component '+rel)
        def read(rel):return json.loads((ROOT/rel).read_bytes())
        group=read('blue_hmce_engineering/G11_TWO_COHORT_LINK_GROUPS.json');a=group['aggregate'];check(group['total_links']==16 and a['source_cue']['all_four_newly_acquired']==12 and a['common_cue_sham']['all_four_newly_acquired']==9 and a['key_only']['all_four_newly_acquired']==7 and a['stock']['all_four_newly_acquired']==2,'actual two-cohort independent acquired link evidence (not counts of prompt variants)')
        old=read('blue_hmce_performance/P25/V23_4057_FROZEN_AUDIT.json');field=read('blue_hmce_performance/P27/V23_FIELD_4057_ACTUAL_AUDIT.json');fc=field['field_comparison'];check(old['terminal']['status']=='FAIL'and old['structural_parity']is False and field['terminal']['status']=='FAIL'and fc['raw_strict_parity']is False and field['raw_strict_parity_waived']is False and field['release_permitted']is False,'preserve actual V23 raw strict parity FAIL, no waiver')
        check(fc['all_changed_raw_leaves_exact_observed_at_candidate'] is True and fc['changed_leaf_final_tokens']=={'observed_at':8}and fc['old']['fields']==fc['kernel_v23']['fields']==577932,'exact observed_at field localization, not normalization')
        pairs=field['actual_source_score_audit']['paired_prefix']['source_cue'];gs=field['actual_source_score_audit']['groups'];g0,g1=gs['source_cue/old'],gs['source_cue/kernel_v23'];check(pairs['exact_nested']==pairs['aligned_nested']==281 and pairs['aligned_panels']==20 and g0['native_scores']==g1['native_scores']==29 and g0['actual_train']==g1['actual_train'],'observed native source/physical/W/score receipts equal over measured comparison, not raw owner equivalence')
        for p in ('V25_EXPANSION_RESULT_v2.json','V28_RESULT.json','V29_RESULT.json'):
            x=read('blue_hmce_engineering/'+p);check(x['native_updates']==0 and x['release_permitted']is False,'detached component evidence only '+p)
        check(read('blue_hmce_engineering/V29_RESULT.json')['held_strict_gain']is False,'V29 failed independent held role gate')
        mirror=read('blue_hmce_engineering/v22_rolefacts/results/V22_ACTUAL_AUDIT.json');geo=read('blue_hmce_engineering/v22_rolefacts/results/V22_GEOMETRY.json');check(mirror['complete'] and mirror['structural_pass'] and mirror['strict_mirrored_role_fact_gate'] and mirror['seed']==4073,'actual V22 strict mirror gate on one seed')
        counts={mode:sum(sum(st['acquired']for st in mirror['metrics'][m+'-'+mode]['strata'].values())for m in ('M0','M1'))for mode in ('source_cue','common_cue_sham')}
        check(counts=={'source_cue':64,'common_cue_sham':36} and len(mirror['complete_identity_intersection']['source_cue'])==4 and not mirror['complete_identity_intersection']['common_cue_sham'],'actual distinct hidden role facts mirror intervention, no independent seed pooling')
        for name,group in geo['results'].items():
            if not name.endswith('-post'):continue
            al=group['alias'];check(all(al[z]['held_same_key_train']==24 and al[z]['unique_all']==8 for z in ('prep_hash','row','read_hash','score_hash'))and al['q_hash']['held_any_train']==al['transport_hash']['held_any_train']==0,'V22 true raw q novelty but no downstream held physical novelty')
        v20=read('blue_hmce_performance/P28/V20_4057_INFRA_ACTUAL_AUDIT.json');t=v20['terminal'];check(v20['complete'] and v20['structural_pass'] and v20['seed']==4057 and t['status']=='COMPLETE' and t['adaptive_strict_gain']is False and v20['strict_held_acquisition_gate']is False and v20['actual_W_path_matched'] and v20['adaptive_W_path_matched_each'] and len(v20['restored'])==5,'actual V20 terminal structure and W path matched, strict adaptive gain FAILED')
        actual={mode:[sum(a['summary'][s]['eventful_incorrect_to_exact'] for s in ('both','grammar_only','pair_only')),sum(a['summary'][s]['both_acquired'] for s in ('both','grammar_only','pair_only'))] for mode,a in t['arms'].items()};check(actual=={m:d['v20'][m] for m in ('source_cue','common_cue_sham','factorized_fixed','factorized_adaptive','factorized_deranged')},'exact actual V20 exposed held acquisition forms/pairs, no adaptive improvement')
        self._bytes=blob;self.digest=MATRIX_SHA
    def data(self):
        check(self.digest==MATRIX_SHA and sha(self._bytes)==MATRIX_SHA,'immutable evidence content');return json.loads(self._bytes)
    def recheck(self):
        check(Evidence().digest==self.digest and sha(self._bytes)==MATRIX_SHA,'same exact evidence/artifact pins before native binding')
    def claim(self):
        d=self.data();return dict(evidence_sha=self.digest,release_permitted=False,native_mode=d['allowed_native_research_mode'],actual_g11_two_cohort=d['source_cue'],actual_v23=d['v23'],v22_mirror=d['v22_mirror'],v20=d['v20'],width=d['width'],property=d['property_state'],identity=d['identity'],blocked_native_components=d['blocked_native_components'])

@dataclass(frozen=True)
class Policy:
    native_mode:str='off'
    property_mode:str='off'
    identity_diagnostic:bool=False
    research_ack:str=''
    def __post_init__(self):
        check(type(self.native_mode)is str and self.native_mode in ('off',NATIVE_MODE),'only disabled or exact qualified G11 source cue research; speculative route/chart/width refused')
        check(type(self.property_mode)is str and self.property_mode in ('off',PROPERTY_MODE),'property modes only off or detached observed-only V25/V28')
        check(type(self.identity_diagnostic)is bool and type(self.research_ack)is str,'explicit immutable scope choices')
        if self.native_mode==NATIVE_MODE:check(self.research_ack==ACK,'acknowledge actual V23 raw parity failure, research not release')
        else:check(self.research_ack=='','no unused native research permission')
        check(not self.identity_diagnostic or self.native_mode==NATIVE_MODE,'identity diagnostic requires declared native literal roster; no native identity transport')
    @property
    def digest(self):return sha(canon(asdict(self)))


def native_profile(core):
    """Actual profile check before *any* V23 prewarm/owner lease.
    No user-supplied shape claim; no width fallback or token restriction.
    """
    import torch
    m=core.moe_cortex;l=core.spiking_language_loop;w=l.w_projector
    check(isinstance(w,torch.Tensor)and w.device.type=='cpu'and w.dtype==torch.float32 and tuple(w.shape)==(516,50257)and bool(torch.isfinite(w).all()),'actual finite CPU full native 516×50257 W')
    check(m.n_columns==4 and m.neurons_per_column==256 and m.n_in==64 and l.d_features==516 and l.architecture_id=='mesh-coincidence-v1-64x2-history'and getattr(l,'decoder_axis',None)is None,'exact qualified 4×256 native profile; no wider or alternate decoder')
    check(getattr(core,'eos_token_id',None)==50256 and tuple(l.token_ids)==tuple(range(50257))and len(l.token_to_col)==50257 and all(l.token_to_col.get(i)==i for i in range(50257)),'complete actual unchanged ordered public output vocabulary')
    return dict(device='cpu',columns=4,neurons_per_column=256,sensory_width=64,read_width=516,vocab=50257,architecture=l.architecture_id,decoder_axis=None)

class PropertySidecar:
    """Detached V28 cell lifecycle wrapping V25 append-only schema.

    This class has no native owner, q, decoder, teacher, native source key or
    native hook parameter. `observe` consumes exact actual literal property
    source bytes only; inferred counterparts are not available to native cue.
    Diagnostic aggregate outputs are explicitly detached. No external model
    or inferred vector accepted by this wrapper.
    """
    def __init__(self,registry,evidence):
        check(type(evidence)is Evidence and evidence.digest==MATRIX_SHA,'exact detached property evidence')
        from bridge_lifecycle_v21 import Registry
        from expandable_property_chart_v25 import Config,ExpandableChart
        from cell_atlas_v28 import CellAtlas
        check(type(registry)is Registry and registry.windows==Config().windows,'exact explicit V25/V28 independent source-family registry (six windows)')
        self._owner=execution();self._registry=registry;self._model=CellAtlas(ExpandableChart(registry,Config()));self._pins=(registry.digest,Config().digest,evidence.digest);self._last=self._model.snapshot()['sha256']
    def _check(self):
        check(self._owner==execution() and self._model.schema.registry.digest==self._pins[0] and self._model.schema.config.digest==self._pins[1] and self._model.snapshot()['sha256']==self._last,'exact independent property owner/registry/state, no foreign mutation')
    def state(self):
        self._check();s=self._model.snapshot();return dict(stream='detached_property_state',state_sha=s['sha256'],schema_sha=s['schema'],registry_sha=self._pins[0],capacity=copy.deepcopy(s['capacity']),native_updates=0,inferred_counterpart_in_native_cue=False,release_permitted=False)
    def observe(self,rows,window):
        self._check();before=self._last
        try:r=self._model.observe(tuple(rows),window)
        except BaseException:
            check(self._model.snapshot()['sha256']==before,'failed observation leaves detached state unchanged');raise
        now=self._model.snapshot();check(r['native_updates']==r['schema']['native_updates']==0,'observed property sidecar has no native update');self._last=now['sha256']
        # Return only source provenance and storage metadata. No replacement
        # features, inferred values or candidate response leave this call.
        return dict(stream='detached_observed_property_window',window=window,source_receipts=copy.deepcopy(r['schema']['source_receipts']),measurement_receipts=copy.deepcopy(r['schema']['measurements']),previous_state_sha=before,state_sha=self._last,schema_sha=now['schema'],capacity=copy.deepcopy(r['capacity']),native_updates=0,inferred_counterpart_in_native_cue=False,release_permitted=False)
    def observed(self,source_id):
        self._check();from property_bridge_v7 import measurements
        s=self._model.schema._sources.get(source_id);check(s is not None,'only actually admitted observed property source; no inferred or unknown identity')
        ms=measurements(s)
        return dict(stream='detached_literal_observed_properties',source_sha=s.digest,source_id=source_id,authority='literal_raw_observed_fields_only',measurements=[dict(ref=m.ref,group=m.group,context=m.situation,mass=m.mass,labels=m.labels,split=m.split,window=m.window,spans=m.spans,observation_sha=m.digest)for m in ms],native_cue=None,native_applied=False)
    def diagnostic(self,rows):
        self._check();import numpy as np
        before=self._last
        # Explicit non-native zero sentinel, NEVER a caller-native cue. The
        # underlying frozen V25/V28 diagnostic requires a 64D passthrough but
        # this API intentionally has no q input or output.
        sentinel=np.zeros(64,dtype=np.float32);r=self._model.diagnostic(tuple(rows),sentinel)
        check(self._model.snapshot()['sha256']==before and r['native_vector_sha']==sha(sentinel.tobytes())and r['native_updates']==0,'held detached diagnostic and dummy vector unchanged')
        aggregate={k:{mode:{z:v for z,v in counts.items()if z!='rows'}for mode,counts in policies.items()}for k,policies in r['metrics'].items()}
        return dict(stream='detached_property_diagnostic',state_sha=before,window=r['window'],metrics=copy.deepcopy(aggregate),native_vector_used=False,native_cue=None,inferred_counterpart_in_native_cue=False,native_updates=0,release_permitted=False)

class IdentityDiagnostics:
    """Supplied literal virtual slots only; no V29 Axis, adaptation/vector path.
    Names come from a verified V23 literal native roster and are not learned
    identity from the experiment. No held-based enrollment or generator.
    """
    def __init__(self,known,evidence):
        check(type(evidence)is Evidence and evidence.digest==MATRIX_SHA,'exact V29 held-failed evidence')
        from local_identity_geometry_v29 import Registry
        self._owner=execution();self._registry=Registry(tuple(sorted(set(known))),capacity=512);self._pin=sha(canon(self._registry.snapshot()))
    def state(self):
        check(self._owner==execution()and sha(canon(self._registry.snapshot()))==self._pin,'supplied diagnostic virtual identity state unchanged')
        return dict(stream='detached_supplied_identity_slots',state_sha=self._pin,slots=len(self._registry.snapshot()['slots']),capacity=self._registry.capacity,adaptive_axis_enabled=False,held_strict_gain=False,native_transport=False,release_permitted=False)
    def describe(self,ref):
        self.state();from local_identity_geometry_v29 import xsha
        i=self._registry.slot(ref)
        return dict(stream='detached_supplied_identity_coordinate',literal_ref=ref,slot=i,anchor_sha=None if i is None else xsha(self._registry.identity(ref)),authority='supplied_literal_roster_only'if i is not None else'unknown_no_virtual_slot',native_transport=False,learned_identity=False)

class BlueFacade:
    """Minimal aggregate contract. Reuses V23's exact owner lease/scopes;
    independent property and identity states never enter those calls.
    `bind_native` requires a caller-owned exact pinned runtime and fresh core.
    This module creates neither owner nor training pair and has no target API.
    """
    def __init__(self,policy=Policy(),*,property_registry=None):
        check(type(policy)is Policy,'exact immutable BLUE policy');self.policy=policy;self._policy=policy;self._policy_sha=policy.digest;self._thread=execution();self._active=False;self._closed=False;self._kernel=None;self._kernel_ref=None;self._bound_once=False;self._identity=None;self._identity_ref=None;self._property=None;self._property_ref=None
        # Fully disabled default neither loads evidence/runtime/torch/sidecar
        # nor prewarms BPE. It never silently wraps stock owner behavior.
        if policy.native_mode=='off'and policy.property_mode=='off':
            check(property_registry is None,'disabled property state takes no registry');self._evidence=None
        else:
            self._evidence=Evidence()
            if policy.property_mode==PROPERTY_MODE:
                check(property_registry is not None,'explicit independent observed-property registry');self._property=PropertySidecar(property_registry,self._evidence);self._property_ref=self._property
            else:check(property_registry is None,'disabled property state takes no registry')
        self._evidence_ref=self._evidence
    def _own(self,idle=True):
        check(not self._closed and self._thread==execution()and self.policy is self._policy and self.policy.digest==self._policy_sha and self._kernel is self._kernel_ref and self._property is self._property_ref and self._identity is self._identity_ref and self._evidence is self._evidence_ref,'exact BLUE policy/owner/independent state binding')
        if idle:check(not self._active,'detached state/service forbidden during live native scope')
    def bind_native(self,runtime,core,sources,*,emit):
        self._own();check(self.policy.native_mode==NATIVE_MODE and not self._bound_once and callable(emit),'explicit one-time G11 research native binding; default disabled')
        self._evidence.recheck()
        import native_hmce_core_v23 as v23
        check(type(runtime)is v23.PinnedNative and type(core)is runtime.Flat and runtime.runtime_sha==self._evidence.data()['runtime_sha'],'exact pinned actual runtime and fresh native owner')
        profile=native_profile(core);check(profile==self._evidence.data()['native_profile'],'actual shape matches qualified research profile')
        # No caller parser/provider injection. Native grammar is V23's exact
        # pinned source_hidden.py and native teacher/writer stay external.
        policy=v23.Policy(enabled=True,source_mode='source_cue',experimental=False,capacity=32)
        roster=v23.SourceInventory(tuple(sources),runtime,policy)
        identity=IdentityDiagnostics(roster.known,self._evidence)if self.policy.identity_diagnostic else None
        self._bound_once=True
        kernel=None
        try:
            kernel=v23.Kernel(runtime,core,roster.sources,policy,emit=emit)
            check(kernel.inventory.digest==roster.digest,'actual V23 literal inventory same as owner-free admission')
            self._kernel=self._kernel_ref=kernel;self._identity=self._identity_ref=identity
            return self.state()
        except BaseException:
            if kernel is not None:kernel.close()
            raise
    def _side_state(self):
        return (None if self._property is None else self._property.state(),None if self._identity is None else self._identity.state())
    @contextlib.contextmanager
    def _native(self,source_ids,training):
        self._own();check(self._kernel is not None and self.policy.native_mode==NATIVE_MODE,'explicit research native binding required; no disabled stock wrapper')
        before=self._side_state();self._active=True
        try:
            cm=self._kernel.train(tuple(source_ids))if training else self._kernel.read(source_ids)
            with cm as core:
                try:yield core
                finally:
                    # Sidecar states are outside V23/native owner. Validate
                    # while the V23 guard is still active; an observed foreign
                    # mutation fails the existing native scope/quarantine.
                    self._own(idle=False);check(self._side_state()==before,'independent property/identity state not changed or applied in native scope')
        finally:self._active=False
    def read(self,source_id):
        check(type(source_id)is str,'one literal registered source ID, not inferred object');return self._native(source_id,False)
    def train(self,source_ids):
        check(type(source_ids)is not str,'sealed native TRAIN sequence, not a string');source_ids=tuple(source_ids);check(source_ids and all(type(x)is str for x in source_ids),'literal registered TRAIN source IDs only; actual ordinary teacher remains caller-native');return self._native(source_ids,True)
    def observe_properties(self,rows,window):
        self._own();check(self._property is not None,'detached property state off');return self._property.observe(rows,window)
    def observed_properties(self,source_id):
        self._own();check(self._property is not None,'detached property state off');return self._property.observed(source_id)
    def diagnose_properties(self,rows):
        self._own();check(self._property is not None,'detached property state off');return self._property.diagnostic(rows)
    def identity_coordinate(self,ref):
        self._own();check(self._identity is not None,'optional identity diagnostic off');return self._identity.describe(ref)
    def state(self):
        self._own();p,i=self._side_state();return dict(policy=asdict(self.policy),policy_sha=self._policy_sha,evidence=None if self._evidence is None else self._evidence.claim(),native=None if self._kernel is None else self._kernel.state(),property=p,identity=i,property_native_applied=False,identity_native_applied=False,raw_strict_parity_waived=False,release_permitted=False)
    def close(self):
        if self._closed:return
        check(self._thread==execution()and not self._active,'close only exact idle owner thread')
        # Release the originally bound V23 kernel even if a failed scope
        # quarantined the owner or caller tampered with the facade fields.
        try:
            if self._kernel_ref is not None:self._kernel_ref.close()
        finally:self._closed=True
    def __enter__(self):self._own();return self
    def __exit__(self,*args):self.close()

"""Read-only native zero-sensory settling and exact-state counterfactuals.

Zero external sensory input is not guaranteed neural silence: endogenous
feedback, chemistry, routing and genuine events still evolve. No decoder or
token event is invoked during settlement. Counterfactuals exchange only
observed fast neuronal tensors from one actual quiet tick; they do not advance
the clock and are explicitly *not* a physical recovery policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.native_slot_bundle import _inventory
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit


@dataclass(frozen=True)
class QuietPolicy:
    max_ticks: int = 0
    refractory_target: float | None = None

    def __post_init__(self):
        if (type(self.max_ticks) is not int or not 0<=self.max_ticks<=32
                or (self.refractory_target is not None and (type(self.refractory_target) not in (int,float)
                    or not math.isfinite(self.refractory_target) or not 0<=self.refractory_target<=1))):
            raise ValueError('Bounded physical quiet policy required')


def physiology(core):
    pools=[c.pyr for c in core.moe_cortex.columns]
    if not pools:raise ValueError('No native pyramidal owners')
    zones=[]
    for i,p in enumerate(pools):
        vals={k:getattr(p,k,None) for k in ('refr','v_s','v_d','v_a','theta','theta_base','energy')}
        if (not all(isinstance(t,torch.Tensor) and t.numel()>0 and bool(torch.isfinite(t).all()) for t in vals.values())
                or len({tuple(t.shape) for t in vals.values()})!=1 or bool((vals['refr']<0).any())):
            raise ValueError('Malformed actual pyramidal physiology')
        zones.append(dict(zone=i,cells=vals['refr'].numel(),refractory_count=int((vals['refr']>0).sum()),
                          refractory_max=float(vals['refr'].max()),mean_v_s=float(vals['v_s'].double().mean()),
                          mean_v_d=float(vals['v_d'].double().mean()),mean_v_a=float(vals['v_a'].double().mean()),
                          mean_base=float(vals['theta_base'].double().mean()),
                          mean_fast_offset=float((vals['theta']-vals['theta_base']).double().mean()),
                          mean_energy=float(vals['energy'].double().mean()),
                          v_s_minus_base_mean=float((vals['v_s']-vals['theta_base']).double().mean()),
                          fast_tensor_sha256=data_sha256(vals)))
    n=sum(z['cells'] for z in zones); r=sum(z['refractory_count'] for z in zones)
    def avg(k):return sum(z[k]*z['cells'] for z in zones)/n
    return dict(tick=int(core.chemistry.tick),phase=str(core.chemistry.phase),zones=zones,
                refractory_fraction=r/n,max_zone_refractory_fraction=max(z['refractory_count']/z['cells'] for z in zones),
                mean_v_s=avg('mean_v_s'),mean_slow_threshold=avg('mean_base'),mean_fast_offset=avg('mean_fast_offset'),
                mean_cell_energy=avg('mean_energy'),mean_zone_atp=float(core.chemistry.zone_atp.double().mean()),
                min_zone_atp=float(core.chemistry.zone_atp.min()),lactate=float(core.chemistry.s.lactate),
                da=float(core.chemistry.s.da),ach=float(core.chemistry.s.ach),ne=float(core.chemistry.s.ne),ado=float(core.chemistry.s.ado))


def protected_witness(core):
    """Explicit stable owner inventory, not a proof of semantic retention.

    Include slow native owner slots, cortical fast/direct weights, learned
    readout and episodic weight banks, and durable source records. Dynamic
    feedback/eligibility/chemistry state is deliberately not frozen.
    """
    _,_,owners,_,_=_inventory(core)
    readout=core.dendritic_plateau_readout; pc=core.pc_readout; ep=core.life.hippo.episodic
    def weight_bank(obj):return {k:v for k,v in vars(obj).items() if k.startswith('w_') and isinstance(v,torch.Tensor)}
    columns=core.moe_cortex.columns
    return {
        'native_owner_slots':data_sha256(owners),
        'cortical_fast_weights':data_sha256([s.w_fast for c in columns for s in (c.w_ff,c.w_fb,c.w_rec)]),
        'cortical_direct_weights':data_sha256([weight_bank(c) for c in columns]),
        'dendritic_weight_banks':data_sha256(weight_bank(readout)),
        'pc_weight_bank':data_sha256([weight_bank(pc),pc.token_embed]),
        'hippocampal_weight_banks':data_sha256(weight_bank(ep)),
        'episodic_records':data_sha256(export_runtime_tree(ep.episodes)),
        'observed_language_records':data_sha256(export_runtime_tree(core.language_memory_records)),
        'hippocampal_n_stored':int(ep.n_stored),
        'replay_events':int(core.life.replay_events),
        'replay_queue_count':len(core.life.replay),
    }


def _admit_read_only(core):
    require_quiescent_prediction_credit(core.spiking_language_loop,'quiet physiology')
    if (not getattr(core,'_evaluation_depth',0) or core.learning_enabled or core.life.learning_enabled
            or core.life.training_active or core.chemistry.phase!='awake'
            or callable(getattr(core,'external_sleep_phase_fn',None))):
        raise ValueError('Quiet study requires quiescent awake read-only receiver and no external sleep callback')


def _frame_receipt(frame,expected):
    raw,final,spikes,activity=(getattr(frame,k,None) for k in ('mesh_winner_zones','mesh_final_source','spikes_by_zone','mesh_activity'))
    if (type(frame.tick_id) is not int or frame.tick_id!=expected
            or not all(isinstance(t,torch.Tensor) for t in (raw,final,spikes,activity))
            or spikes.ndim!=3 or raw.shape!=spikes.shape[1:] or final.shape!=raw.shape or activity.shape!=raw.shape
            or not bool(torch.isfinite(spikes).all() and torch.isfinite(activity).all())
            or bool((spikes<0).any() or (activity<0).any() or ((raw<-1)|(raw>=spikes.shape[0])).any()
                    or ((final<-2)|(final>=spikes.shape[0])).any())):
        raise ValueError('Malformed real quiet tick frame')
    fresh=final>=0; rec=final==-2; silent=final==-1; proposal=raw>=0
    if bool(((fresh & (raw!=final))|(silent&proposal)|((activity>0)!=~silent)).any()):
        raise ValueError('Quiet physical mesh source conservation mismatch')
    count=lambda x:int(torch.count_nonzero(x))
    if getattr(frame,'mesh_zonal_eligibility',None) is not None or getattr(frame,'mesh_recurrent_eligibility',None) is not None:
        raise ValueError('Quiet tick unexpectedly emitted plastic mesh credit eligibility')
    return dict(tick_id=expected,active_zones=list(frame.active_zone_ids),source_spikes=count(spikes),
                raw_proposals=count(proposal),fresh_winners=count(fresh),recurrent_winners=count(rec),silent_cells=count(silent),
                source_sha256=data_sha256([spikes,raw,final,activity]))


def settle_quiet(core,policy):
    """Advance real native clock under already-admitted evaluation; never reset."""
    if type(policy) is not QuietPolicy:raise TypeError('Explicit immutable QuietPolicy required')
    _admit_read_only(core)
    before=physiology(core);protected=protected_witness(core)
    decoder_before=(int(core.spiking_language_loop.total_steps),int(core.spiking_language_loop.total_updates))
    def ready(p):return policy.refractory_target is not None and p['max_zone_refractory_fraction']<=policy.refractory_target and p['phase']=='awake' and p['min_zone_atp']>core.chemistry.cfg.theta_energy
    state=before;rows=[]
    for _ in range(policy.max_ticks):
        if ready(state):break
        tick=int(core.chemistry.tick)
        stimulus=torch.zeros(core.life.n_input,dtype=torch.float32,device=core.moe_cortex.w_router.device)
        out=core.life.tick(core,stimulus,concepts=None,hippocampal_learning_override=False,token_event=False)
        frames=tuple(out.zone_event_frames)
        if len(frames)!=1 or int(core.chemistry.tick)!=tick+1 or core.moe_cortex.global_clock_tick!=tick+1:
            raise RuntimeError('Quiet tick did not advance one actual native physical clock')
        receipt=_frame_receipt(frames[0],tick+1);state=physiology(core)
        rows.append(dict(frame=receipt,physiology=state,relay_norm=float(core.life.last_relay_norm)))
        if state['phase']!='awake':raise RuntimeError('Quiet protocol reached non-awake phase; reject rather than force wake')
    if protected_witness(core)!=protected:raise RuntimeError('Quiet exposure changed protected learned owner or memory record inventory')
    if (int(core.spiking_language_loop.total_steps),int(core.spiking_language_loop.total_updates))!=decoder_before:
        raise RuntimeError('Quiet exposure unexpectedly ran decoder or learning')
    status=('fixed_budget_complete' if policy.refractory_target is None else 'refractory_criterion_met' if ready(state) else 'cap_exhausted_without_readiness')
    return dict(status=status,policy={'max_ticks':policy.max_ticks,'refractory_target':policy.refractory_target},
                physical_ticks=len(rows),before=before,after=state,rows=rows,protected_witness=protected,
                protected_owners_unchanged=True,decoder_steps_unchanged=True,zero_external_sensory=True,
                neural_silence_assumed=False,criterion_is_not_language_acceptance=True)


FAST_FIELDS=('refr','v_s','v_d','v_a')


def capture_fast_state(core):
    return tuple(tuple(getattr(c.pyr,k).detach().clone() for k in FAST_FIELDS) for c in core.moe_cortex.columns)


def _omitted_paths(core,fields):
    return tuple(('moe_cortex','state','attributes','columns',i,'attributes','pyr','attributes',k)
                 for i in range(len(core.moe_cortex.columns)) for k in fields)


def swap_observed_fast_state(core,donor,fields):
    """Apply privately captured local counterfactual in an outer read-only trial.

    The caller obtains donor from one actual quiet tick of the identical
    owner. Prove the snapshot differs only at explicit selected tensor paths.
    This is nonphysical (no elapsed time), never a deployable reset.
    """
    _admit_read_only(core);fields=tuple(fields)
    if not fields or len(set(fields))!=len(fields) or any(k not in FAST_FIELDS for k in fields) or len(donor)!=len(core.moe_cortex.columns):
        raise ValueError('Invalid observed fast state field inventory')
    replacements=[]
    for c,values in zip(core.moe_cortex.columns,donor,strict=True):
        if len(values)!=len(FAST_FIELDS):raise ValueError('Invalid donor field inventory')
        for k in fields:
            current=getattr(c.pyr,k);source=values[FAST_FIELDS.index(k)]
            if (not isinstance(source,torch.Tensor) or source.shape!=current.shape or source.dtype!=current.dtype
                    or source.device!=current.device or not bool(torch.isfinite(source).all())
                    or (k=='refr' and bool((source<0).any()))):raise ValueError('Invalid observed donor tensor geometry')
            replacements.append((current,source))
    versions={};snap=core.export_runtime_state(reuse_tensors=True,versions=versions)
    paths=_omitted_paths(core,fields);before=data_sha256(snap,omit_paths=paths)
    if any(t._version!=v for t,v in versions.values()):raise RuntimeError('Receiver changed during fast-state hash')
    pre=physiology(core);protected=protected_witness(core)
    with torch.no_grad():
        for current,source in replacements:current.copy_(source)
    versions={};snap=core.export_runtime_state(reuse_tensors=True,versions=versions)
    if data_sha256(snap,omit_paths=paths)!=before or any(t._version!=v for t,v in versions.values()) or protected_witness(core)!=protected:
        raise RuntimeError('External state changed during local counterfactual')
    if any(data_sha256(c)!=data_sha256(s) for c,s in replacements):raise RuntimeError('Fast donor did not materialize exactly')
    return dict(fields=list(fields),before=pre,after=physiology(core),physical_ticks=0,all_other_runtime_bytes_equal=True,
                protected_owners_unchanged=True,nonphysical_counterfactual=True,release_permitted=False)

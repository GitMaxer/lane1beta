"""AGN v1 actual physical branch-contact benchmark, never native language.

Usage (from exact repo checkout):
  python -m experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.native_audit --native --seed 17817

The existing HMT14 fixture creates a disposable 2x32 actual Flat integrated
organism, 7 native dendritic branches / 64 total afferents per column. Source
roles are author-declared HMT addresses of nine local vocabulary tokens; no
external tokenizer/assets, HKB, SLL, decoding or target answer. Load and ATP
are measured normalized physiology, not joules. This bounded CPU experiment
cannot qualify large-scale native generalization or autonomous semantic roles.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile
import sys
from time import perf_counter_ns

import numpy as np

from .agn import AGNEncoder, SparseEventCodec, LANES
from .native_adapter import BranchAdapter, array, digest, l2, contact_mask

SEEDS=(17817,17819)
ARMS=('stock','flat','typed','adaptive')
FIT=((0,3,6),(1,4,7),(2,5,8),(0,4,8),(1,5,6),(2,3,7))
HELD=((0,5,7),(5,0,7),(1,3,8),(3,1,8),(2,4,6),(2,6,4),(0,3,7),(2,5,6))
COLLISION_PAIRS=((0,1),(2,3),(4,5))
DISTINCT_PAIRS=((0,2),(2,4),(4,6))
FIT_REPEATS=3
TEST_TICKS=3
CONTACT_BUDGET=32
DOSE_FRACTION=.25


def _native_sha(owner):
    """Independent physical weights/contact support; no SLL/Mesh internals."""
    h=sha256(b'agn-native-physical-owner-v1'); h.update(digest(owner.moe_cortex.w_router).encode())
    for c in owner.moe_cortex.columns:
        d=c.dendrite
        for x in (d.mask,d.w_syn,d.w_branch_cascade,d.alpha,d.w_apical_gate,
                  c.w_ff.w_slow,c.w_fb.w_slow,c.w_rec.w_slow):
            h.update(digest(x).encode())
    return h.hexdigest()


def _new_owner(seed,root):
    import torch
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    q=fixture.owner(seed,root)
    # The published fixture selects 2x32, c_m=.1, nonstochastic cells. These
    # same deliberate fixture settings are used in every arm. No additional
    # threshold, phase, routing, chemistry or spike-event actuation is used.
    if q.moe_cortex.n_columns!=2 or q.moe_cortex.neurons_per_column!=32:
        raise RuntimeError('native tiny fixture shape changed')
    if int(q.life.cfg.ticks_per_token)!=1:
        raise RuntimeError('one tick fixture required')
    return q


@dataclass(frozen=True)
class _WireFrame:
    values: np.ndarray
    active: tuple
    @property
    def current(self): return self.values


class Source:
    """Shared actual native sensory addresses and separate geometric roles."""
    def __init__(self,owner,seed,event_budget):
        import torch
        self.encoder=AGNEncoder(seed+910)
        self.codec=SparseEventCodec() if event_budget is not None else None
        self.event_budget=event_budget
        self.table=owner.vsa_encoder.compile_harmonic_microzones(list(range(9))).flat.copy()
        self.table_sha=digest(self.table)
        self.cues=tuple(owner.vsa_encoder.project_token_to_cortex(i).detach().float().clone()
                        for i in range(9))
        self.cue_sha=digest(torch.stack(self.cues))

    def sensory(self,key):
        import torch
        import torch.nn.functional as F
        # Deliberately controlled common stock cue (same unordered sensory
        # multiset for swap pairs). This is an input-collision localization
        # test, NOT a claim stock language phase encoding is order-blind.
        return F.normalize(torch.stack([self.cues[i] for i in sorted(key)]).sum(0),dim=0)

    def frame(self,key):
        f=self.encoder.encode(tuple(self.table[i] for i in key))
        if self.codec is None:
            return f,f,dict(logical_coordinates=int(np.count_nonzero(f.current)),wire_events=None)
        packet=self.codec.encode(f,budget=self.event_budget)
        r=packet.reconstruct(weighted=True)
        active=tuple(bool(a) and bool(np.any(r[b])) for b,a in enumerate(f.active))
        return f,_WireFrame(r,active),dict(logical_coordinates=int(np.count_nonzero(r)),
            wire_events=packet.events,wire_bytes=packet.wire_nbytes,rate_pulses=packet.rate_pulses)


def _stock_branches(owner,out):
    """Capture actual authoritative native post-state, without any hook."""
    f=out.zone_event_frames[0]; rows=[]
    for cid in map(int,out.active_expert_ids):
        d=owner.moe_cortex.columns[cid].dendrite
        post=array(f.spikes_by_zone[cid]);mask=contact_mask(d)
        rows.append(dict(zone=cid,tick=int(f.tick_id),
            branch_activity=array(d._last_branch_act).tolist(),branch_voltage=array(d.branch_v).tolist(),
            plateau=(array(d.plateau)>0).tolist(),predicted_soma=array(d._last_somatic_pred).tolist(),
            soma_spikes=post.tolist(),spike_count=int(np.count_nonzero(post)),
            native_weight_sha=digest(d.w_syn), mask_sha=digest(mask),
            contact_ownership_counts=mask.sum(axis=1).tolist(),delivered_norm=0.,relative_norm=0.,
            matched_requested=0.,delivered_contacts=0,per_branch_contacts=[0]*7,
            native_tree_ns=None,contact_projection_ns=0,adapter_total_ns=0,projection_multiply_adds=0))
    return rows


def _actual_tick(owner,source,key,mode,adapter=None,*,learn=False):
    """Exactly one unmodified life.present_fast physical event plus AGN scope."""
    before=int(owner.chemistry.tick)
    if before!=owner.moe_cortex.global_clock_tick:
        raise RuntimeError('initial shared physical clock mismatch')
    t0=perf_counter_ns();cue=source.sensory(key);f=wire=None
    geom=dict(logical_coordinates=0,wire_events=None)
    if mode not in ('stock','disabled'):
        f,wire,geom=source.frame(key)
    geometry_ns=perf_counter_ns()-t0
    chemistry_before=array(owner.chemistry.zone_atp).tolist()
    ado_before=array(owner.chemistry.zone_ado).tolist()
    if adapter is not None:
        adapter.begin(wire,learning=learn)
    # No SLL or language function called. The native integrated driver retains
    # all physical feedback, metabolism, hippocampal physiology and routing.
    begin=perf_counter_ns()
    if adapter is None:
        out=owner.life.present_fast(owner,cue,hippocampal_learning_override=False)
    else:
        with adapter.scope(disposable=True):
            out=owner.life.present_fast(owner,cue,hippocampal_learning_override=False)
    physical_ns=perf_counter_ns()-begin
    tick=int(owner.chemistry.tick);frames=tuple(out.zone_event_frames)
    if tick!=before+1 or tick!=owner.moe_cortex.global_clock_tick or len(frames)!=1 or int(frames[0].tick_id)!=tick:
        raise RuntimeError('not exactly one actual integrated physical tick/frame')
    settle_begin=perf_counter_ns()
    if adapter is None:
        branches=_stock_branches(owner,out); updates=[]
    else:
        branches,updates=adapter.finish(out)
    observed_lanes=np.zeros(7,bool);goa_updates=0
    if mode=='adaptive' and learn:
        # In this bounded diagnostic, GOA receives only lanes that actually
        # delivered nonzero native branch contacts AND had a real local soma
        # event. It learns local circular moment, not a causal task gradient.
        for r in branches:
            if r['spike_count']>0:
                observed_lanes|=np.asarray(r['per_branch_contacts'])>0
        if np.any(observed_lanes):
            c=float(np.mean([r['chemistry']['atp']*(1.-r['chemistry']['ado']) for r in branches]))
            goa_updates=source.encoder.observe(f,chemistry=float(np.clip(c,0.,1.)),observed_lanes=observed_lanes)
    settlement_ns=perf_counter_ns()-settle_begin
    if digest(source.table)!=source.table_sha:
        raise RuntimeError('immutable native source geometry changed')
    current=[]
    for cid in map(int,out.active_expert_ids):
        p=owner.moe_cortex.columns[cid].pyr
        # Effective physiological currents already pass native synaptic release.
        current.append(dict(zone=cid,ff_abs=float(np.abs(array(p.last_i_ff)).sum()),
                            fb_abs=float(np.abs(array(p.last_i_fb)).sum()),
                            inh_abs=float(np.abs(array(p.last_i_inh)).sum())))
    telem=owner.life.last_tick
    if not isinstance(telem,dict) or int(telem.get('tick',-1))!=tick or 'load_observed' not in telem:
        raise RuntimeError('actual native normalized load receipt missing')
    spikes=array(frames[0].spikes_by_zone)
    row=dict(key=list(key),tick_start=before,tick=tick,physical_ticks=1,
             sensory_sha=digest(cue),source_hmt_sha=source.table_sha,
             geometry_sha=(digest(f.current) if f is not None else None),active_experts=list(map(int,out.active_expert_ids)),
             spikes=spikes.tolist(),spike_count=int(np.count_nonzero(spikes)),
             chemistry_before_atp=chemistry_before,chemistry_after_atp=array(owner.chemistry.zone_atp).tolist(),
             chemistry_before_ado=ado_before,chemistry_after_ado=array(owner.chemistry.zone_ado).tolist(),
             applied_load=list(map(float,telem['load_applied'])),observed_load=list(map(float,telem['load_observed'])),
             currents=current,branches=branches,updates=updates,goa_updates=int(goa_updates),
             goa_observed_lanes=observed_lanes.tolist(),geometry_ns=geometry_ns,physical_ns=physical_ns,
             settlement_ns=settlement_ns,elapsed_ns=geometry_ns+physical_ns+settlement_ns,**geom)
    return row


def _checkpoint(owner):
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    return capture_native_checkpoint(owner)


def _initial_state(seed,root,event_budget,mode):
    q=_new_owner(seed,root);source=Source(q,seed,event_budget)
    a=(BranchAdapter(q,mode=mode,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
       if mode!='stock' else None)
    return q,source,a


def _state_sha(checkpoint):
    return checkpoint.state['runtime_sha256']


def _physical_signature(row):
    return dict(tick=row['tick'],sensory=row['sensory_sha'],active=row['active_experts'],spikes=row['spikes'],
                atp=row['chemistry_after_atp'],ado=row['chemistry_after_ado'],
                load=row['observed_load'],branches=[dict(zone=b['zone'],activity=b['branch_activity'],
                    voltage=b['branch_voltage'],plateau=b['plateau'],prediction=b['predicted_soma'],
                    soma=b['soma_spikes']) for b in row['branches']])


def _disabled_pair(seed,root,event_budget):
    """Unhooked stock and disabled scope on separately constructed owners."""
    paths=[]
    for mode in ('stock','disabled'):
        q,src,a=_initial_state(seed,root,event_budget,mode); initial=_checkpoint(q)
        weights=_native_sha(q)
        rows=[_actual_tick(q,src,k,mode,a) for k in FIT[:3]]
        final=_checkpoint(q)
        if weights!=_native_sha(q): raise RuntimeError('native weights changed during disabled qualification')
        paths.append(dict(mode=mode,initial_sha=_state_sha(initial),final_sha=_state_sha(final),
                          weight_sha=weights,rows=rows))
    x,y=paths
    parity=(x['initial_sha']==y['initial_sha'] and x['final_sha']==y['final_sha']
            and x['weight_sha']==y['weight_sha'] and
            [_physical_signature(r) for r in x['rows']]==[_physical_signature(r) for r in y['rows']])
    if not parity:
        raise RuntimeError('disabled native hook was not bit-exact stock')
    return dict(bit_exact=parity,paths=paths,ticks=sum(len(x['rows']) for x in paths))


def _paired(seed,root,event_budget):
    """Frozen same owner/state causal fork: equal first-call Δ L2, distinct geometry."""
    q=_new_owner(seed,root);src=Source(q,seed,event_budget);anchor=_checkpoint(q);w=_native_sha(q)
    trials=[]
    for mode in ('stock','flat','typed'):
        with q.evaluation_context(strict_content=True):
            a=(BranchAdapter(q,mode=mode,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
               if mode!='stock' else None)
            row=_actual_tick(q,src,HELD[0],mode,a,learn=False)
        if _checkpoint(q)!=anchor or _native_sha(q)!=w:
            raise RuntimeError('paired actual native rollback failed')
        trials.append(dict(mode=mode,rollback=True,row=row))
    f,t=trials[1]['row'],trials[2]['row'];flat={r['zone']:r for r in f['branches']};typed={r['zone']:r for r in t['branches']}
    common=set(flat)&set(typed)
    # Routing owns its input before the hook; new branch geometry must not
    # influence same-event zone routing. Doses match up to actual FP32 cast.
    same_routes=f['active_experts']==t['active_experts']
    matched=same_routes and all(abs(flat[z]['delivered_norm']-typed[z]['delivered_norm'])<=2e-6 for z in common)
    if not matched or not common:
        raise RuntimeError('flat/typed same-state physical dose mismatch')
    return dict(trials=trials,ticks=len(trials),same_state=True,matched_dose=matched,same_routes=same_routes,
        delivered_norm_by_zone={str(z):[flat[z]['delivered_norm'],typed[z]['delivered_norm']] for z in sorted(common)},
        branch_profiles_differ=any(flat[z]['branch_activity']!=typed[z]['branch_activity'] for z in common),
        soma_spikes_differ=f['spikes']!=t['spikes'])


def _trace_vector(rows):
    b=[];v=[];p=[];s=[]
    for t in rows:
        branch,voltage,plateau=np.zeros((2,7)),np.zeros((2,7)),np.zeros((2,7))
        for q in t['branches']:
            z=q['zone'];branch[z]=np.asarray(q['branch_activity']).mean(axis=(0,1))
            voltage[z]=np.asarray(q['branch_voltage']).mean(axis=(0,1))
            plateau[z]=np.asarray(q['plateau']).mean(axis=(0,1))
        b.append(branch);v.append(voltage);p.append(plateau);s.append(np.asarray(t['spikes'])!=0)
    return tuple(np.asarray(z).reshape(-1) for z in (b,v,p,s))


def _selectivity(evaluation):
    profiles=[_trace_vector(r['rows']) for r in evaluation]
    def pair(i,j):
        b,v,p,s=profiles[i];bb,vv,pp,ss=profiles[j]
        # Raw physical separability, not trained task correctness or ability to
        # generalize: spike Hamming is defined even for all-silent cases.
        return dict(pair=[i,j],same_sensory=evaluation[i]['rows'][0]['sensory_sha']==evaluation[j]['rows'][0]['sensory_sha'],
                    branch_l2=l2(b-bb),voltage_l2=l2(v-vv),plateau_hamming=float(np.mean(p!=pp)),
                    spike_hamming=float(np.mean(s!=ss)),spike_changed=int(np.count_nonzero(s!=ss)),
                    spike_union=int(np.count_nonzero(s|ss)),both_silent=not bool(np.any(s|ss)))
    return dict(collision_pairs=[pair(*r) for r in COLLISION_PAIRS],distinct_pairs=[pair(*r) for r in DISTINCT_PAIRS],
                unique_branch_profiles=len({digest(r[0]) for r in profiles}),
                unique_spike_profiles=len({digest(r[3]) for r in profiles}),cases=len(evaluation),
                silent_cases=sum(not np.any(r[3]) for r in profiles))


def _time_load(rows):
    if not rows:return {}
    loads=np.asarray([r['observed_load'] for r in rows],np.float64)
    atp=[float(np.mean(r['chemistry_before_atp'])-np.mean(r['chemistry_after_atp'])) for r in rows]
    ado=[float(np.mean(r['chemistry_after_ado'])-np.mean(r['chemistry_before_ado'])) for r in rows]
    branches=[b for r in rows for b in r['branches']]
    updates=[u for r in rows for u in r['updates']]
    return dict(ticks=sum(r['physical_ticks'] for r in rows),spikes=sum(r['spike_count'] for r in rows),
        mean_normalized_load=float(loads.mean()),sum_normalized_load=float(loads.sum()),
        sum_atp_drop=float(sum(atp)),mean_atp_drop=float(np.mean(atp)),mean_ado_rise=float(np.mean(ado)),
        sum_ff_abs=float(sum(c['ff_abs'] for r in rows for c in r['currents'])),
        sum_fb_abs=float(sum(c['fb_abs'] for r in rows for c in r['currents'])),
        sum_inh_abs=float(sum(c['inh_abs'] for r in rows for c in r['currents'])),
        mean_physical_ns=float(np.mean([r['physical_ns'] for r in rows])),
        median_physical_ns=float(np.median([r['physical_ns'] for r in rows])),
        median_total_ns=float(np.median([r['elapsed_ns'] for r in rows])),
        median_geometry_ns=float(np.median([r['geometry_ns'] for r in rows])),
        median_settlement_ns=float(np.median([r['settlement_ns'] for r in rows])),
        contact_calls=len(branches),delivered_contacts=sum(b['delivered_contacts'] for b in branches),
        mean_realized_delta=float(np.mean([b['delivered_norm'] for b in branches])) if branches else 0.,
        max_relative_delta=max((b['relative_norm'] for b in branches),default=0.),
        median_contact_projection_ns=float(np.median([b['contact_projection_ns'] for b in branches])) if branches else 0.,
        median_native_tree_ns=(float(np.median([b['native_tree_ns'] for b in branches if b['native_tree_ns'] is not None]))
                               if any(b['native_tree_ns'] is not None for b in branches) else None),
        update_count=sum(bool(x['accepted']) for x in updates),update_status=dict(Counter(x['status'] for x in updates)),
        goa_observed_lane_updates=sum(r['goa_updates'] for r in rows))


def run(seed,root,event_budget=None):
    import torch
    torch.set_num_threads(1)
    disabled=_disabled_pair(seed,root,event_budget)
    paired=_paired(seed,root,event_budget)
    arms={};initial=None;initial_weight=None;hmt_sha=None
    for mode in ARMS:
        q,src,a=_initial_state(seed,root,event_budget,mode)
        birth=_checkpoint(q);weight=_native_sha(q)
        if initial is None:initial=birth;initial_weight=weight;hmt_sha=src.table_sha
        elif birth!=initial or weight!=initial_weight or src.table_sha!=hmt_sha:
            raise RuntimeError('arm initial actual owner state/weights/source differ')
        start_adapt=a.parameter_digest if a is not None else None
        training=[]
        for epoch in range(FIT_REPEATS):
            rng=np.random.default_rng(seed+100+epoch)
            for i in rng.permutation(len(FIT)):
                training.append(_actual_tick(q,src,FIT[int(i)],mode,a,learn=True))
        anchor=_checkpoint(q)
        if _native_sha(q)!=weight:raise RuntimeError('native contact/weight freeze changed during AGN fit')
        frozen_adapt=a.parameter_digest if a is not None else None
        evaluation=[]
        for key in HELD:
            with q.evaluation_context(strict_content=True):
                rows=[_actual_tick(q,src,key,mode,a,learn=False) for _ in range(TEST_TICKS)]
            if _checkpoint(q)!=anchor or _native_sha(q)!=weight:
                raise RuntimeError('held actual physical owner failed exact rollback')
            if a is not None and a.parameter_digest!=frozen_adapt:
                raise RuntimeError('held evaluation changed learned overlay')
            evaluation.append(dict(key=list(key),rows=rows,rollback=True))
        evalrows=[x for r in evaluation for x in r['rows']]
        arms[mode]=dict(initial_sha=_state_sha(birth),fit_final_sha=_state_sha(anchor),native_weight_sha=weight,
            native_weights_unchanged=True,source_hmt_sha=src.table_sha,source_cue_sha=src.cue_sha,
            parameter_before=start_adapt,parameter_after=frozen_adapt,training=training,evaluation=evaluation,
            train_metrics=_time_load(training),eval_metrics=_time_load(evalrows),
            selectivity=_selectivity(evaluation),
            physical_contact_capacity=CONTACT_BUDGET,
            external_parameter_bytes=(sum(c.parameter_bytes for c in a.controller) if a is not None else 0),
            external_state_bytes=(sum(c.state_bytes for c in a.controller) if a is not None else 0),
            contact_chart_bytes=(sum(c.sparse_map_bytes for c in a.chart) if a is not None else 0))
    primary=sum(a['train_metrics']['ticks']+a['eval_metrics']['ticks'] for a in arms.values())
    return dict(status='complete_native_physical_diagnostic',origin='actual_integrated_flat_cpu',
                seed=seed,shape=[2,32],native_branches=7,physical_afferents_total=64,
                logical_lanes=list(LANES),production_enabled=False,native_skill_claim=False,
                energy_units='normalized ATP/ADO/load and absolute current proxy; not joules',
                event_budget=event_budget,contact_budget=CONTACT_BUDGET,delta_fraction=DOSE_FRACTION,
                source='actual native HMT coordinates; author declared role slots; shared controlled bag cue',
                native_learning_frozen=True,no_language_decode=True,
                independent_native_owners_per_arm=True,fit_repeats=FIT_REPEATS,test_ticks_per_case=TEST_TICKS,
                disabled_parity=disabled,paired=paired,arms=arms,primary_ticks=primary,
                total_ticks=primary+disabled['ticks']+paired['ticks'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--native',action='store_true');p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--event-budget',type=int,default=None,help='optional separate sparse proposal arm, default full logical lanes')
    a=p.parse_args()
    if not a.native:p.error('explicit --native disposable physical qualification opt-in required')
    if a.event_budget is not None and not 7<=a.event_budget<=7*64:p.error('event budget must be 7..448')
    with redirect_stdout(sys.stderr), tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/'merges.txt').write_text('#version: 0.2\n')
        result=(run(a.seed,root,a.event_budget) if a.seed is not None else
                {'status':'complete_native_physical_panel','seeds':[run(s,root,a.event_budget) for s in SEEDS]})
    print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)


if __name__=='__main__':main()

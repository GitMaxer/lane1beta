"""Actual Flat source-frame capture and native SLL event-feature pilot.

Fresh small CPU instances, no checkpoint and no native writer. Authored
factorial inputs, exact Stage-6 raw model revision (possibly unqualified).
Gain 4 is a diagnostic sensory intervention, not standard semantic input.
The pilot is deliberately underpowered for cross-group native credit.
"""
from __future__ import annotations
import argparse,copy,json,random
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
from .native_probe import ASSETS
from .native_composition_probe import acquire
from .native_intrinsic_probe import _receipt
from .composition import learn,held_report
from .event_credit import Scope,Tick,Trace,Factorial,contrast,matched,ARMS
from .semantic_atlas import _sha

HORIZON=24
GAINS=(1.,4.)

def arr(t):
    return t.detach().cpu().contiguous().numpy().copy()

def clocks(core):
    return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)

def fingerprint(core):
    # A named partial dependency receipt, not a full runtime/checkpoint hash.
    h=sha256()
    h.update(_receipt(core.dendritic_plateau_readout).encode())
    for name,value in (("sll_projector",core.spiking_language_loop.w_projector),
                       ("atp",core.chemistry.zone_atp),("ado",core.chemistry.zone_ado)):
        a=arr(value);h.update(name.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(str(clocks(core)).encode())
    h.update(str(core.chemistry.phase).encode())
    return h.hexdigest()

def capture(core,scope,group,state,arm,value,torch,cache):
    start=clocks(core)
    if start[0]!=start[1]:raise RuntimeError("common physical start clock required")
    before=fingerprint(core)
    x=torch.tensor(value,dtype=torch.float32)
    frames=[];ticks=[];formal=[];combined=[];metabolism=[]
    loop=core.spiking_language_loop
    with core.evaluation_context(strict_content=True,external_backup_cache=cache):
        for i in range(1,scope.horizon+1):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            if clocks(core)!=(start[0]+i,start[1]+i):
                raise RuntimeError("full physical tick missing")
            fs=tuple(out.zone_event_frames)
            if len(fs)!=1 or fs[0].tick_id!=start[1]+i:
                raise RuntimeError("missing exact native frame")
            f=fs[0]
            if f.mesh_final_source is None or f.mesh_activity is None:
                raise RuntimeError("missing final MESH source (no proposal fallback)")
            src=arr(f.mesh_final_source).reshape(-1)
            mesh=arr(f.mesh_activity).reshape(-1)
            spikes=arr(f.spikes_by_zone)
            if not np.issubdtype(src.dtype,np.integer) or spikes.shape[0]!=scope.zones:
                raise RuntimeError("invalid native source geometry")
            t=Tick(int(f.tick_id),str(core.chemistry.phase),
                   tuple(sorted(map(int,f.active_zone_ids))),
                   tuple(int(np.count_nonzero(row)) for row in spikes),
                   tuple(map(int,src)),tuple(map(float,mesh)))
            ticks.append(t)
            frames.append(copy.deepcopy(f))
            formal.append(float(out.combined_formal_l5_drive.detach().float().norm()))
            combined.append(float(out.combined_l5_drive.detach().float().norm()))
            metabolism.append({"ATP":arr(core.chemistry.zone_atp).tolist(),
                               "Ado":arr(core.chemistry.zone_ado).tolist()})
        # Exact native Coincidence SLL feature extractor on the captured
        # physical frames. No invented logits, no teacher token, no prediction
        # credit, no learned-vocabulary or speech claim.
        features=loop.cortical_features(SimpleNamespace(
            zone_event_frames=tuple(frames),language_onset=True))
        if not bool(torch.isfinite(features).all()):
            raise RuntimeError("nonfinite native event features")
        sll_event=bool(loop.last_spike_nonzero)
        feature_norm=float(features.norm())
        if tuple(loop.last_mesh_vector_tick_ids)!=tuple(t.tick for t in ticks):
            raise RuntimeError("SLL clock/frame alignment mismatch")
        if not sll_event and feature_norm>1e-8:
            raise RuntimeError("eventless native feature not zero")
    if clocks(core)!=start or fingerprint(core)!=before:
        raise RuntimeError("strict evaluation rollback mismatch")
    # Include actual captured source response in the receipt. Aggregate results
    # only are printed; per-cell arrays remain in process.
    receipt=_sha([scope.runtime,scope.regime,group,state,arm,arr(x).tolist(),
                  [dict(tick=t.tick,phase=t.phase,active=t.active,spikes=t.spikes,
                        source=t.source,mesh=t.mesh) for t in ticks]])
    trace=Trace(scope,group,state,receipt,arm,tuple(map(float,arr(x))),start[1],tuple(ticks))
    events=[t.tick-start[1] for t in trace.ticks if t.zones]
    # SLL uses the final-source tag; the stricter credit gate also requires
    # same-tick nonzero tagged activity and actual source-zone spikes.
    return trace,dict(arm=arm,source_receipt=receipt,input_norm=float(x.norm()),
                      ticks=scope.horizon,event_offsets=events,
                      raw_spikes_by_tick=[sum(t.spikes) for t in ticks],
                      final_zonal_cells_by_tick=[sum(z>=0 for z in t.source) for t in ticks],
                      strict_credit_event_count=len(events),sll_event=sll_event,
                      sll_feature_norm=feature_norm,native_sll_clock_match=True,
                      formal_l5_norm_by_tick=formal,combined_deep_drive_norm_by_tick=combined,
                      atp_ado_start=metabolism[0],atp_ado_end=metabolism[-1],
                      rollback_clocks_and_named_receipt=True)

def drive(v,gain):
    v=np.asarray(v,dtype=np.float64)
    norm=float(np.linalg.norm(v))
    return v*gain/norm if norm>1e-12 else np.zeros(64)

def raw_predictions(model, group):
    """Keep the batch and support dimensions aligned for both operand orders."""
    predicted, ps = model.predict(group.left[:1], group.right[:1])
    swapped, ss = model.predict(group.right[:1], group.left[:1])
    if (predicted.shape != (1, 64) or swapped.shape != (1, 64)
            or ps.shape != (1,) or ss.shape != (1,)):
        raise RuntimeError("factorial operand/support shape mismatch")
    return (predicted[0], swapped[0]), bool(ps[0]), bool(ss[0])

def run(core,seed,torch,cache,source_commit):
    before=clocks(core)
    sig,parts,source=acquire(core)
    if clocks(core)!=before:raise RuntimeError("input-only advanced physical clocks")
    fit,sel,cal,held=parts["stock64"]
    # Frozen first held group: no selecting a responsive group after looking.
    group=held[0]
    try:
        op,fit_report,base=learn(sig["stock64"],fit,sel,cal)
    except ValueError as ex:
        if str(ex)!="unidentifiable constant operand":raise
        op=None
        fit_report={"qualified":False,"status":"unidentifiable_constant_operand"}
    if op is not None:
        result=held_report(op,base,held)
        raw_values,supported,swap_supported=raw_predictions(op.model,group)
        raw_arms=("raw_prediction","raw_swapped")
        qualified=bool(op.qualified and supported)
        digest=op.digest
    else:
        result={"status":"not_available"}
        raw_arms=raw_values=()
        supported=swap_supported=qualified=False
        digest=_sha(["observed-only",source["receipt"]])
    runs={}
    for gain in GAINS:
        scope=Scope(_sha([source_commit,"Flat-2x128",seed]),digest,
                    f"same-start repeated sensory gain={gain:g}/horizon={HORIZON}",
                    "native",int(core.moe_cortex.n_columns),
                    int(core.spiking_language_loop.mesh_population_size),HORIZON)
        name=_sha([group.group,seed,gain])
        state=fingerprint(core)
        values=(*group.outcomes,group.outcomes[0],*raw_values,np.zeros(64))
        traces=[];diag=[]
        for arm,value in zip((*ARMS,*raw_arms,"zero"),values):
            t,r=capture(core,scope,name,state,arm,drive(value,gain),torch,cache)
            traces.append(t);diag.append(r)
        # Input collapse is legitimate negative evidence, not a fabricated contrast.
        try:
            q=Factorial(tuple(traces[:5]))
        except ValueError as ex:
            if "distinct factorial arms" not in str(ex):raise
            factorial={"status":"collapsed_input_factorial"}
        else:
            _,status,d=contrast(q)
            factorial=dict(status=status,**d)
        comparisons={}
        for i in range(5,len(traces)):
            y,status,d=matched((traces[0],traces[i],traces[4]))
            if y is not None:
                d["relative_observed_response_error"]=float(np.linalg.norm(y[1]-y[0])/
                                                           max(float(np.linalg.norm(y[0])),1e-12))
                d["repeat_relative"]=float(np.linalg.norm(y[2]-y[0])/
                                           max(float(np.linalg.norm(y[0])),1e-12))
            comparisons[traces[i].arm]=dict(status=status,**d)
        if fingerprint(core)!=state or clocks(core)!=before:raise RuntimeError("inter-arm state drift")
        runs[str(gain)]={"scope":scope.regime,"factorial":factorial,"comparisons":comparisons,
                         "arms":diag,"physical_ticks":len(traces)*HORIZON,
                         "native_credit_qualified":False,
                         "reason":"one factorial group per fixed seed/gain scope; no independent calibration population",
                         "write_authority":False}
        print(seed,"gain",gain,"factorial",factorial,
              "event_counts",[r["strict_credit_event_count"] for r in diag],
              "sll_events",[r["sll_event"] for r in diag],"comparisons",comparisons,flush=True)
    return dict(input_receipt=source,operator=fit_report,stage6_input_held=result,
                raw_prediction_operand_support=supported,raw_swapped_operand_support=swap_supported,
                raw_prediction_qualified=qualified,
                groups_per_regime=1,clocks_restored=True,runs=runs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--source-commit",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat, ExternalEvaluationBackupCache
    for name,digest in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("BPE SHA mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual disposable Flat source frame and SLL event-feature pilot, no speech or writer",
            "source_commit":a.source_commit,"seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,
                  cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            with ExternalEvaluationBackupCache() as cache:r=run(core,seed,torch,cache,a.source_commit)
        finally:core.close()
        output["seeds"][str(seed)]=r
        a.out.write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":main()

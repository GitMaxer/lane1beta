"""Budgeted actual native tagged sleep replay, matched physical controls.

Actual tiny wrapper constructor, 1-ms physical Life ticks, matched initial
chemistry. Compare existing SCCO conductance/rate/calcium actuator modes
without editing ATP, loads, phase duration, sleep gate or clock after onset.
"""
from __future__ import annotations
import argparse,copy,gzip,json,math,statistics,tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import torch

from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.organism_core import ZiwagoOrganism
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_physical_swr import physical_swr_trial
from ziwago.research.cam_tagged_budget import TaggedBudget,tagged_replay_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

ARMS=("native_gate","fixed","forecast")
BUDGET=4096
HOLDOUT=(("neurons basal","predictions"),("apical sensory","integrate"),("bottom-up neurons","signals"),("dendrites predictions","top-down"))
COLUMNS=("tick","phase","atp0","atp1","effective_load0","effective_load1","load_source_tick",
         "spikes","tagged_replay","ado0","ado1","ach","process_s")


def score(c,cases):
    if not c.chemistry.is_awake:raise RuntimeError("Do not evaluate an asleep organism as awake retention")
    sha=_identity(c)
    report=run_native_generation_probe(c,cases,max_tokens=4,max_physical_ticks=512,max_seconds=180.,
             detailed_delivery=True,query_preparation_mode=MODE,recovery_windows=1)
    if _identity(c)!=sha:raise RuntimeError("Wake evaluation failed exact restoration")
    return report


def run(seed,arms,energy):
    c,*_=_build_forks(seed)
    origin=_identity(c);source=runtime_source_sha256()
    with tempfile.TemporaryDirectory(prefix="cam24_wrapper_") as d:
        # Same established repository test technique: only the construction of
        # the small disposable core is substituted; all real wrapper methods,
        # physiological and cortical callbacks, REM dreamer and state execute.
        with patch("ziwago.organism_core.ZiwagoPureSynapticDialogueOrganismV14",return_value=c):
            w=ZiwagoOrganism(seed=seed,knowledge_dir=Path(d),integration_config=c.life.cfg,auto_load_checkpoint=False)
        pairs=[TokenizedDialogPair("cam_xxiv_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in SPECS]
        decl=tuple((f"presentation-{i%2}",i//2) for i in range(len(pairs)))
        sha=_identity(c);manifest=training_manifest(pairs,MODULES,1,MODE)
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=decl,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chronology:
            trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        snap=c.export_runtime_state();trained_sha=data_sha256(snap)
        wrapper_before=data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])
        cases=[GenerationCase(f"seen-{i}",f"seen-{i}",q,(a,)) for i,(q,a) in enumerate(SPECS)]
        cases.extend(GenerationCase(f"reserve-{i}",f"reserve-{i}",q,(a,)) for i,(q,a) in enumerate(HOLDOUT))
        baseline=score(c,cases);results={}
        for name in arms:
            c.load_runtime_state(snap,remove_missing_attributes=True)
            if _identity(c)!=trained_sha or data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])!=wrapper_before:
                raise RuntimeError("Exact shared origin not restored")
            mode,selection="phase","chronological"
            c.scco_metabolic_mode=mode
            ch=c.chemistry;h=c.life.hippo.episodic
            ch.zone_ado.fill_(.7);ch.s.ach=.41;ch.process_s=.6;ch.s.ado=.6
            if energy=="low":ch.zone_atp.fill_(.85)
            init=dict(tick=int(ch.tick),cortex_tick=int(c.moe_cortex.global_clock_tick),atp=ch.zone_atp.tolist(),
                      ado=ch.zone_ado.tolist(),process_s=float(ch.process_s),ach=float(ch.s.ach),bank=data_sha256(h.episodes),queue=len(c.life.replay),replay_events=c.life.replay_events,replay_synapses=c.life.replay_synapses)
            event_start=len(ch.phase_events)
            trace=[];reports=[];last_report=None;max_error=0.;last_bout=None
            r=ch.physiology_cfg.sleep_recovery_multiplier/ch.physiology_cfg.atp_recovery_tau_ms
            b=ch.physiology_cfg.atp_burn_per_ms
            threshold=ch.physiology_cfg.atp_wake_threshold
            sustainable=r*(1./threshold-1.)/b
            anchor=_identity(c)
            treatment=(nullcontext([]) if name=="native_gate" else tagged_replay_trial(c,TaggedBudget(name),
                anchor_sha256=anchor,source_sha256=source,disposable=True))
            with physical_swr_trial(w,mode=selection,anchor_sha256=anchor,source_sha256=source,disposable=True,max_bouts=4) as scoped,treatment as tagged:
                for _ in range(BUDGET):
                    old=ch.zone_atp.tolist()
                    old_phase=ch.phase
                    # Exact native sleep wrapper owns the request on first tick.
                    out=w.sleep_cycle(max_ticks=1)
                    t=c.life.last_tick
                    tick=int(ch.tick);load=t["effective_load_applied"];atp=ch.zone_atp.tolist()
                    if (tick != init["tick"]+len(trace)+1 or t["tick"]!=tick
                        or t["load_applied_at_tick"]!=tick or t["load_applied_source_tick"]!=tick-1
                        or int(c.moe_cortex.global_clock_tick)!=init["cortex_tick"]+len(trace)+1):
                        raise RuntimeError("Physical clock/causal load receipt mismatch")
                    # All ticks begin as NREM/REM after native request. Both sleep
                    # phases use same recovery coefficient. Wake transition is
                    # at the end of the final 1-ms native integration.
                    for aa,ll,observed in zip(old,load,atp,strict=True):
                        rate=r+b*ll;target=r/rate
                        pred=target+(aa-target)*math.exp(-rate)
                        max_error=max(max_error,abs(pred-observed))
                    trace.append([tick,ch.phase,*atp,*load,t["load_applied_source_tick"],
                                 t["spikes"],t["replay"],*ch.zone_ado.tolist(),float(ch.s.ach),float(ch.process_s)])
                    bout=out.get("started_tick")
                    if last_bout is not None and bout!=last_bout:
                        if last_report is None:raise RuntimeError("Missing prior bout receipt")
                        reports.append(last_report)
                    # Preserve last complete report only at phase change, SWR
                    # or last step (a new NREM report overwrites the old one).
                    if old_phase!=ch.phase or len(trace)==BUDGET or out["completed"]:
                        last_report=copy.deepcopy(out)
                    last_bout=bout
                    if out["completed"]:break
                reports.append(copy.deepcopy(out))
            if max_error>2e-12:raise RuntimeError("Native ATP equation failed independent audit")
            if len(trace)!=ch.tick-init["tick"] or len(trace)>BUDGET:raise RuntimeError("Native sleep duration mismatch")
            events=copy.deepcopy(ch.phase_events[event_start:])
            if data_sha256(h.episodes)!=init["bank"]:raise RuntimeError("Resident bank changed in challenge")
            actual=sum(row[8] for row in trace)
            if actual!=c.life.replay_events-init["replay_events"] or len(c.life.replay)!=init["queue"]-actual:
                raise RuntimeError("Physical tagged queue/event ledger mismatch")
            if name!="native_gate" and (actual>8 or sum(r["actual_replay"] for r in tagged)!=actual):
                raise RuntimeError("Scoped budget did not account actual tagged events")
            wake=score(c,cases) if out["completed"] else None
            if data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])!=wrapper_before:
                raise RuntimeError("Unexpected external dreamer/world mutation in empty graph fixture")
            results[name]=dict(mode=mode,selection=selection,initial=init,ticks=len(trace),phase=ch.phase,
              completed=bool(out["completed"]),actual_transitions=events,bout_reports=reports,scoped=scoped,
              max_atp_equation_error=max_error,sustainable_load=sustainable,final_atp=ch.zone_atp.tolist(),
              final_process_s=float(ch.process_s),final_vlpo=float(ch.vlpo),final_ox=float(ch.s.ox),
              mean_load=statistics.mean((row[4]+row[5])/2 for row in trace),
              above_sustainable_ticks=sum((row[4]+row[5])/2>sustainable for row in trace),
              physical_spikes=sum(row[7] for row in trace),tagged_replay_ticks=sum(row[8] for row in trace),
              wake_retention=wake,trace=trace,tagged_scope=tagged,queue_after=len(c.life.replay),
              actual_matching_synapses=c.life.replay_synapses-init["replay_synapses"])
            print(seed,energy,name,len(trace),ch.phase,results[name]["final_atp"],actual,results[name]["actual_matching_synapses"],max_error,
                  sum(r["transition_report"]["accepted"] for r in scoped),
                  None if wake is None else wake["completed_correct"],flush=True)
        return dict(seed=seed,energy=energy,source_sha256=source,origin_sha256=origin,training_manifest=manifest,
                    trained_sha256=trained_sha,chronology=chronology,training_updates=trained["spiking_token_updates"],
                    pre_sleep_wake=baseline,arms=results,trace_columns=COLUMNS)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--arms",nargs="+",default=list(ARMS));p.add_argument("--energy",choices=["normal","low"],nargs="+",default=["normal","low"]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or not a.arms or len(a.arms)!=len(set(a.arms)) or any(x not in ARMS for x in a.arms):
        p.error("Unused output and bounded arms/seeds")
    rows=[run(s,a.arms,e) for s in a.seeds for e in a.energy]
    with a.out.open("xb") as f:
        with gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as g:
            g.write(json.dumps(dict(status="NATIVE_TAGGED_REPLAY_BUDGET_NOT_ACCEPTED",fixtures=rows,
                      G3_tested=False,release_permitted=False),separators=(",",":"),allow_nan=False).encode())
if __name__=="__main__":main()

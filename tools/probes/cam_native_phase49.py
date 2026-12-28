"""Actual physiological NREM source-bound historical SLL readout writes."""
import argparse,copy,json,tempfile
from pathlib import Path
from unittest.mock import patch
import torch

from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,inventory,evaluate,retention_delta
from tools.probes.cam_native_phase36 import mistake_wave
from ziwago.organism_core import ZiwagoOrganism
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_mistake_projector import MistakePolicy,mistake_projector_trial
from ziwago.research.cam_projector_replay import event_replay_capture_trial
from ziwago.research.cam_physical_swr import physical_swr_trial
from ziwago.research.cam_sleep_event_bridge import bind_sleep_events,sleep_event_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def capture(core,make,indices,initial,source,plan):
    pairs=make();m=training_manifest(pairs,MODULES,1,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    decl=tuple((f"actual-path-{i%2}",i//2) for i in range(len(pairs)))
    with yoked_training_trial(core,mode="active",positions=positions,training_sha256=m,anchor_sha256=initial,
        source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=POLICIES["native"],train_pairs=pairs,
        training_sha256=m,anchor_sha256=initial,source_sha256=source,disposable=True) as queries, episode_chronology_trial(
        core,train_pairs=pairs,declarations=decl,training_sha256=m,anchor_sha256=initial,source_sha256=source,disposable=True) as chrono, fork_training_trial(
        core,policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=m,anchor_sha256=initial,source_sha256=source,disposable=True) as credit, mistake_projector_trial(
        core,policy=MistakePolicy("observe"),train_pairs=pairs,training_sha256=m,anchor_sha256=initial,source_sha256=source,disposable=True) as gate, event_replay_capture_trial(
        core,training_sha256=m,source_sha256=source,disposable=True) as cap:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES)
    return dict(manifest=m,physical_ticks=int(core.chemistry.tick)-start,updates=result["spiking_token_updates"],query_receipts=queries,
         physical_receipts=physical,credit_receipts=credit,gate=gate,capture=cap,chronology=chrono)

def sham_plan(index,rows):
    """Match actual callback payload order; each assigned event genuinely observed elsewhere."""
    observed=[r for r in rows if "event_index" in r]
    by={b.payload_sha256:b.event_indices for b in index.bindings}
    possible={i:[j for digest,indices in by.items() if digest!=r["payload_sha256"] for j in indices] for i,r in enumerate(observed)}
    assignment={}
    def assign(i,seen):
        for j in possible[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assignment or assign(assignment[j],seen):
                assignment[j]=i;return True
        return False
    for i in range(len(observed)):
        if not assign(i,set()):raise RuntimeError("No complete alternate actual source plan")
    inverse={i:j for j,i in assignment.items()}
    return tuple((r["payload_sha256"],inverse[i]) for i,r in enumerate(observed))

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    with tempfile.TemporaryDirectory(prefix="cam_sleep_event_wrapper_") as folder:
        with patch("ziwago.organism_core.ZiwagoPureSynapticDialogueOrganismV14",return_value=c):
            w=ZiwagoOrganism(seed=seed,knowledge_dir=Path(folder),integration_config=c.life.cfg,auto_load_checkpoint=False)
        initial=c.export_runtime_state();init=data_sha256(initial)
        def restore(state,digest):
            c.load_runtime_state(state,remove_missing_attributes=True)
            assert _identity(c)==digest and c.external_sleep_phase_fn==w._on_sleep_phase
        make,indices=curriculum(c,old,1,"cam_physical_sleep_source_capture")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init)
        old_train=capture(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
        trained=c.export_runtime_state();trained_sha=data_sha256(trained)
        wrapper_before=data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])
        loop=c.spiking_language_loop
        historical=[dict(**{k:v for k,v in e.items() if k!="feature"},feature=e["feature"].tolist()) for e in loop.cam_event_replay_bank]
        bank_sha=data_sha256(loop.cam_event_replay_bank)
        def read_only_eval(groups):
            # The quiet read-only evaluator explicitly rejects any external sleep
            # callback. Temporarily detach only during its exact restored study.
            assert c.chemistry.is_awake and c.external_sleep_phase_fn==w._on_sleep_phase
            digest=_identity(c)
            c.external_sleep_phase_fn=None
            try:return evaluate(c,groups,("native",))
            finally:
                c.external_sleep_phase_fn=w._on_sleep_phase
                assert _identity(c)==digest
        old_baseline=read_only_eval({"old":old,"fresh":fresh})
        results={};alternate=None;newpilot=newplan=None
        nm,ni=curriculum(c,wave,1,"cam_sleep_source_new_wave")
        for mode in ("observe","linked","sham"):
            restore(trained,trained_sha)
            assert data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])==wrapper_before
            idx=bind_sleep_events(c,chronology=old_train["chronology"],gate_rows=old_train["gate"]["rows"],bank_sha256=bank_sha,
                anchor_sha256=trained_sha,source_sha256=source,namespace=data_sha256(["sleep-source",seed,old_train["manifest"]]),disposable=True)
            c.scco_metabolic_mode="phase";ch=c.chemistry
            ch.zone_ado.fill_(.7);ch.s.ach=.41;ch.process_s=.6;ch.s.ado=.6
            anchor=_identity(c);start_tick=int(ch.tick);start_clock=int(c.moe_cortex.global_clock_tick)
            W=loop.w_projector.detach().clone();trace=[]
            with physical_swr_trial(w,mode="chronological",anchor_sha256=anchor,source_sha256=source,disposable=True,max_bouts=4) as swr, sleep_event_trial(
                w,index=idx,mode=mode,anchor_sha256=anchor,source_sha256=source,budget=16,gain=1.,sham_plan=alternate if mode=="sham" else None,disposable=True) as events:
                for _ in range(4096):
                    out=w.sleep_cycle(max_ticks=1);tick=int(ch.tick);t=c.life.last_tick
                    assert tick==start_tick+len(trace)+1 and int(c.moe_cortex.global_clock_tick)==start_clock+len(trace)+1
                    trace.append([tick,ch.phase,*ch.zone_atp.tolist(),*t["effective_load_applied"],t["load_applied_source_tick"],t["spikes"],t["replay"],*ch.zone_ado.tolist(),float(ch.s.ach),float(ch.process_s)])
                    if out["completed"]:break
            if not out["completed"] or not ch.is_awake:raise RuntimeError("Native full sleep did not complete")
            if mode=="observe":
                assert torch.equal(loop.w_projector,W)
                alternate=sham_plan(idx,events)
                if not alternate:raise RuntimeError("Physical native replay supplied no bound source event")
            else:
                assert trace==results["observe"]["trace"],"Matched physical sleep trace changed"
                assert [v["selection"] for v in swr]==[v["selection"] for v in results["observe"]["swr"]]
                if sum(x["write"] for x in events)!=len(alternate):raise RuntimeError("Matched actual local budget differs")
            assert data_sha256([w.world_graph.export_state_dict(),w.isomorphism_dreamer.export_state_dict()])==wrapper_before
            sleep_state=c.export_runtime_state();sleep_sha=data_sha256(sleep_state)
            sleep_eval=read_only_eval({"old":old,"fresh":fresh})
            if mode=="observe":
                newpilot,newplan=_wave(c,nm,ni,2,sleep_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
                restore(sleep_state,sleep_sha)
            new=mistake_wave(c,nm,ni,2,sleep_sha,source,newplan,MistakePolicy("observe"));_same_exposure(newpilot,new)
            evaluated=read_only_eval({"old":old,"new_train_probe":new_probe,"fresh":fresh})
            results[mode]=dict(sleep_anchor=anchor,actual_sleep_ticks=len(trace),completed=True,trace=trace,swr=swr,
                callback_rows=events,bindings=[b.__dict__ for b in idx.bindings],start_W=W.tolist(),end_sleep_W_sha256=data_sha256(sleep_state["spiking_language_loop"]["w_projector"]),
                sleep_eval=sleep_eval,new_training=new,evaluation=evaluated)
            print(seed,mode,len(trace),len(events),sum(x["write"] for x in events),
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
        restore(initial,init)
        return dict(seed=seed,source_sha256=source,old_training=old_train,historical_bank=historical,bank_sha256=bank_sha,
            old_baseline=old_baseline,sham_plan=alternate,new_pilot=newpilot,arms=results,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[167,173,179]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output, bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_PHYSIOLOGICAL_SLEEP_SOURCE_READOUT_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

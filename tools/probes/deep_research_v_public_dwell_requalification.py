#!/usr/bin/env python3
"""Independent public event-stream native adaptive-dwell observation.

Not the missing historical SPEECH-004 runner or reproduction of S003. Natural
gate admissions only; no fabricated refractory states, no target injection.
"""
import argparse,json,sys,hashlib,random
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_durable_owner_history import streams
from test_v19_spiking_language import tiny_core
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
def rng():
    return data_sha256((torch.get_rng_state(),repr(random.getstate()),repr(np.random.get_state())))
def fresh():
    random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206)
    c=tiny_core()
    if getattr(c,"_neuromod_reference",None) is None:c._neuromod_reference=dict(c._raw_neuromod_gains())
    t=c.chemistry.tick
    c.train_wave_with_neuromodulator_reward([TokenizedDialogPair("diagnostic-fixture",[1,3],[1,2,3,4,5,6,7],2.5)])
    c.life.training_active=False
    return c,c.chemistry.tick-t
def pres(c,p,on):
    return c.life.present(c,p,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1],dwell_value_signal=0.,dwell_min_ticks=1,token_event_at_start=True,dwell_refractory_continuation=on,capture_refractory_dwell=True)
def frame_digest(f):
    return data_sha256((f.tick_id,f.active_zone_ids,f.spikes_by_zone,f.mesh_final_source))
def ref_tick(c,p):
    return c.life.tick(c,p,hippocampal_learning_override=False,token_event=False,capture_refractory_dwell=True,route_lock_ids=[0,1])
@torch.no_grad()
def run(source,stride=6):
    rows=[];records=[];fault=None;tot=dict(training_ticks=0,trajectory_ticks=0,actual_candidate_ticks=0,actual_reference_ticks=0,actual_fault_ticks=0)
    for idx,stream in source:
        c,train=fresh();tot["training_ticks"]+=train
        try:
            input_hash=data_sha256(stream);n=0;reason={}
            for i,v in enumerate(stream):
                # fixed source-only repeat mapping to the real 64-D fixture;
                # no target or synthetic membrane/refractory initialization.
                p=v.repeat((c.life.n_input+len(v)-1)//len(v))[:c.life.n_input]
                if i%stride==0 and str(c.chemistry.phase)=="awake":
                    before=data_sha256(c.export_runtime_state());rb=rng()
                    with c.evaluation_context():
                        a=pres(c,p,True);ha=data_sha256(c.export_runtime_state());arp=rng()
                        ar=a.dwell_telemetry;at=int(ar["actual_ticks"]);extra=int(ar["continuation_ticks"])
                        af=[frame_digest(f) for f in a.zone_event_frames]
                    if data_sha256(c.export_runtime_state())!=before or rng()!=rb:raise RuntimeError("actual candidate evaluation rollback")
                    with c.evaluation_context():
                        b=pres(c,p,False);bt=int(b.dwell_telemetry["actual_ticks"]);bf=[frame_digest(f) for f in b.zone_event_frames]
                        if extra:
                            z=ref_tick(c,p);bf.extend(frame_digest(f) for f in z.zone_event_frames);bt+=1
                        hb=data_sha256(c.export_runtime_state());brp=rng()
                    if data_sha256(c.export_runtime_state())!=before or rng()!=rb:raise RuntimeError("actual reference rollback")
                    if at!=bt or af!=bf or ha!=hb or arp!=brp:raise RuntimeError(f"actual physical candidate/reference mismatch at {idx}:{i}, {ar}")
                    if any(set(f.active_zone_ids)!={0,1} for f in a.zone_event_frames):raise RuntimeError("actual explicit route lock not obeyed")
                    tot["actual_candidate_ticks"]+=at;tot["actual_reference_ticks"]+=bt;why=ar["continuation_reason"];reason[why]=reason.get(why,0)+1;n+=1
                    rows.append(dict(index=idx,source_tick=i,source_input_sha256=input_hash,candidate_state_sha256=ha,reference_state_sha256=hb,actual_ticks=at,continuation_ticks=extra,continuation_reason=why,frame_sha256=af,first_valid_event_tick=ar.get("first_valid_event_tick"),explicit_route_lock=[0,1],exact=True))
                    if extra and fault is None:
                        # Fault only after a genuinely admitted second physical
                        # tick, never fabricated to force the gate.
                        old=c.life.tick;calls=[]
                        def fault_tick(*args,**kw):
                            out=old(*args,**kw);calls.append((bool(kw.get("token_event")),data_sha256(c.export_runtime_state())))
                            if len(calls)==2:raise RuntimeError("research-only injected fault after actual continuation")
                            return out
                        try:
                            with c.evaluation_context():
                                with patch.object(c.life,"tick",fault_tick):pres(c,p,True)
                        except RuntimeError as err:
                            if "research-only injected fault" not in str(err):raise
                        else:raise RuntimeError("fault not reached")
                        if len(calls)!=2 or [z[0] for z in calls]!=[True,False] or data_sha256(c.export_runtime_state())!=before or rng()!=rb:raise RuntimeError("actual continuation fault rollback")
                        tot["actual_fault_ticks"]+=len(calls);fault=dict(index=idx,source_tick=i,ticks=len(calls),token_onset=[z[0] for z in calls],full_state_and_rng_rollback=True)
                # Actual independent baseline source trajectory, one physical
                # tick for every source record, never using speculative state.
                c.life.tick(c,p,hippocampal_learning_override=False,token_event=True,capture_refractory_dwell=False,route_lock_ids=[0,1]);tot["trajectory_ticks"]+=1
            records.append(dict(index=idx,source_input_sha256=input_hash,observed_windows=n,reasons=reason,actual_trajectory_ticks=len(stream),actual_fixture_train_ticks=train))
        finally:
            if hasattr(c,"close"):c.close()
    return dict(records=records,rows=rows,totals=tot,natural_admissions=sum(z["continuation_ticks"] for z in rows),actual_fault=fault,source_screen_stride=stride,release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--records",type=int,default=4);q.add_argument("--offset",type=int,default=0);q.add_argument("--stride",type=int,default=6);q.add_argument("--acoustic",action="store_true");a=q.parse_args();torch.set_num_threads(1)
    r=run(streams(a),a.stride);a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");r.pop("rows");(a.output_dir/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(r,flush=True)
if __name__=="__main__":main()

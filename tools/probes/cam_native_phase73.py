"""Actual native signed residual guard versus earlier worst-case guard."""
import argparse,json
from pathlib import Path
from contextlib import nullcontext
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_mesh_ternary import mesh_ternary_trial
from ziwago.research.cam_mesh_weighted_certificate import weighted_mesh_trial
from ziwago.research.cam_residual_certificate import residual_certificate_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        # Common old native learning, no quantizer.
        make,indices=curriculum(c,old,1,"cam_mesh_ternary_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();anchor=data_sha256(state);baseline=evaluate(c,{"old":old},("native",))
        make,indices=curriculum(c,wave[:6],1,"cam_mesh_ternary_new")
        pilot,plan=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,anchor);arms={}
        for mode,policy,cap in (("feedback_observe","observe",.005),("guard_small","guard",.001),("residual_guard","guard",.001)):
            with mesh_ternary_trial(c,mode="feedback",anchor_sha256=anchor,source_sha256=source,disposable=True) as rows, weighted_mesh_trial(
                c,policy=policy,cap=cap,disposable=True) as certificates,(residual_certificate_trial(c,disposable=True) if mode=="residual_guard" else nullcontext()):
                t,_=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,t)
            assert rows and len({tuple(r["ticks"]) for r in rows})==len(rows)
            result=evaluate(c,{"old":old,"new_train_probe":new_probe[:3],"fresh":fresh},("native",))
            arms[mode]=dict(training=t,credit_rows=rows,certificates=certificates,evaluation=result)
            print(seed,mode,len(rows),sum(len(r["ticks"]) for r in rows),sum(r["dense_bytes"] for r in rows),sum(r["wire_bytes"] for r in rows),
                sum(r["dense_vs_used_weight_drift"] for r in rows),sum(x["used_quant"] for x in certificates),sum(x["actual_transport_bytes"] for x in certificates),
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in result["results"]["native"].items()],flush=True)
            restore(state,anchor)
        return dict(seed=seed,source_sha256=source,old_training=old_train,old_baseline=baseline,new_pilot=pilot,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[593,599,601]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SIGNED_RESIDUAL_MESH_CERTIFICATE",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

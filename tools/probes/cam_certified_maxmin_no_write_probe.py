"""Actual native adverse bank requalification of certified no-write policies."""
import argparse,gzip,json
from pathlib import Path
from tools.probes.cam_native_phase21 import MODULES,MODE,_build_forks
from tools.probes.cam_source_pair_credit_probe import fixture,collect,bank,TRAIN_KEYS
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,apply_certified_maxmin

def run(seed,steps,reference,expected):
    c,*_=_build_forks(seed);keys,pairs,dec,line,_=fixture(c,seed)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["certified-maxmin-no-write",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        fit=[collect(c,index,keys[j],j,w,v,end,terminal=True) for j in TRAIN_KEYS for w,v in (("A",5),("B",15))]
        x,y,t,selected,terminal_selected=bank(c,fit);bank_sha=data_sha256([x,y,t])
        assert bank_sha==reference["bank_sha256"]
        assert selected==[tuple(x) for x in reference["selected"]] and terminal_selected==[tuple(x) for x in reference["terminal_selected"]]
        receipt=apply_certified_maxmin(c,policy=MaxMinPolicy(max_iterations=steps),X=x,Y=y,T=t,bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
        assert receipt["status"]==expected and receipt["actual_projector_atomic_writes"]==0 and _identity(c)==anchor
        assert receipt["projector_before_sha256"]==receipt["projector_after_sha256"]
        return dict(seed=seed,source_sha256=source,train_ticks=end,stores=len(chrono),selected=selected,terminal_selected=terminal_selected,reference_bank_sha256=reference["bank_sha256"],
            receipt=receipt,exact_owner_unchanged=True,adverse_real_requalification=True,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    base=Path(__file__).resolve().parents[2]/"docs/archive"
    cases=[(1013,1024,"cam_phase93_source_credit_fresh_2026-12-28.json.gz","certified_infeasible"),(1033,1,"cam_phase94_maxmin_fresh_2026-12-28.json.gz","unresolved_no_write")]
    rows=[]
    for seed,steps,file,expected in cases:
        with gzip.open(base/file,"rt",encoding="utf-8") as f:raw=json.load(f)
        ref=next(r for r in raw["fixtures"] if r["seed"]==seed)
        result=run(seed,steps,ref,expected);rows.append(result);print(seed,result["receipt"]["status"],result["receipt"]["dual_upper"],result["receipt"]["native_fp32_primal_lower"],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="REAL_NATIVE_ADVERSE_NO_WRITE_PASS",rows=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()

"""Actual physical Flat read-only generation: out-of-domain bitguard bypass."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase17 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,
    QuietPolicy,settle_quiet,admit_forks,score_fork_pairs)
from ziwago.research.cam_ca3_bitguard import BitGuardRule,bitguard_trial
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def run(seed,rule):
    core,old,dev,reserve,_=_build_forks(seed);init=core.export_runtime_state();sha=data_sha256(init)
    clock=int(core.chemistry.tick);source=runtime_source_sha256()
    make,indices=curriculum(core,old,2,"cam_phase6_train_synthetic")
    def restore(state,digest,tick):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest or int(core.chemistry.tick)!=tick:raise RuntimeError("Native language anchor failed rollback")
    try:
        pilot,plan=_wave(core,make,indices,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(init,sha,clock)
        pre,_=_wave(core,make,indices,1,sha,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,pre)
        pinned=_identity(core);post_tick=int(core.chemistry.tick);owner=core.life.hippo.episodic
        pairs=dev+reserve;decl=admit_forks(core,pairs);cases=[c for p in pairs for c in (p.stop,p.go)]
        result={}
        for name in ("ordinary","bitguard"):
            with core.evaluation_context(strict_content=True):
                settle=settle_quiet(core,QuietPolicy(8,.10));prepared=_identity(core)
                def free():
                    return run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,
                        query_preparation_mode="consistent",max_physical_ticks=4096,max_seconds=180.)
                if name=="ordinary":r=free();observations=[]
                else:
                    with bitguard_trial(owner,rule,core=core,disposable=True) as observations:r=free()
                if _identity(core)!=prepared:raise RuntimeError("Native free probe changed prepared anchor")
                result[name]=dict(free_pairs=score_fork_pairs(decl,r["rows"]),physical_ticks=r["physical_ticks"],
                    settled=settle,ca3_read_receipts=observations,
                    cases=[{k:v[k] for k in ("case_id","observed_output","completed_correct","finish_reason")} for v in r["rows"]])
            if _identity(core)!=pinned or int(core.chemistry.tick)!=post_tick:raise RuntimeError("Native physical guard changed anchor")
        r=result["bitguard"];ordinary=result["ordinary"]
        assert r["ca3_read_receipts"] and all(x["source"]=="native_unmodified" for x in r["ca3_read_receipts"])
        assert {k:v for k,v in r.items() if k!="ca3_read_receipts"}=={k:v for k,v in ordinary.items() if k!="ca3_read_receipts"}
        return dict(seed=seed,source_sha256=source,actual_training_ticks=pre["physical_ticks"],n_ca3=owner.cfg.n_ca3,arms=result,restored=True)
    finally:restore(init,sha,clock)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--rule-from",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("Unused output")
    data=json.loads(a.rule_from.read_text());r=data["rule"]
    for k in ("mean","scale","weight"):r[k]=tuple(r[k])
    rule=BitGuardRule(**r);rows=[]
    for seed in (17,31,53):
        item=run(seed,rule);rows.append(item)
        x=item["arms"]["bitguard"];print(seed,item["n_ca3"],x["physical_ticks"],len(x["ca3_read_receipts"]),set(i["reason"] for i in x["ca3_read_receipts"]),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="NATIVE_PHYSICAL_OUT_OF_DOMAIN_BYPASS",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()

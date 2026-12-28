"""Cross-check default native behavior and overhead using identical external fixture."""
import argparse,datetime,json,time
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,inventory,MODULES,evaluate
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def normalize(state):
    core=state["core"];paths=[]
    for i,rec in enumerate(core.get("language_memory_records",[])):
        stamp=rec["observed_at"]
        if not isinstance(stamp,str) or datetime.datetime.fromisoformat(stamp).tzinfo is None:raise ValueError("Invalid wall-clock stamp")
        rec["observed_at"]="wall-observation-time";paths.append(["core","language_memory_records",i,"observed_at"])
    cache=core.get("_apical_episode_cache")
    if cache is not None:
        for i,entry in enumerate(cache["memory_stamp"]["items"]):
            f=entry["items"]
            if len(f)==2 and f[1] is None:continue
            if len(f)!=6 or not isinstance(f[0],str) or not all(type(f[k]) is int for k in (1,2,5)):raise ValueError("Unexpected cache pid stamp")
            for k in (1,2,5):f[k]=0;paths.append(["core","_apical_episode_cache","memory_stamp","items",i,"items",k])
    return data_sha256(state),paths

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    # Ordinary native training path, no experimental training or replay scopes.
    initial_tick=int(c.chemistry.tick);origin_sha=_identity(c);steps=[];t0=time.perf_counter()
    for i,items in enumerate((old,wave[:6]),start=1):
        make,_=curriculum(c,items,2,"cam_default_integrated_benchmark")
        pairs=make();prior=int(c.chemistry.tick);t=time.perf_counter()
        receipt=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules=MODULES)
        steps.append(dict(wave=i,seconds=time.perf_counter()-t,ticks=int(c.chemistry.tick)-prior,
            token_updates=receipt["spiking_token_updates"],loss=receipt.get("spiking_loss"),
            responses=receipt.get("response_tokens_trained"),events=receipt.get("spiking_feature_nonzero_tokens")))
    train_seconds=time.perf_counter()-t0;post=_identity(c)
    state=c.export_runtime_state();assert data_sha256(state)==post
    normalized,paths=normalize(state)
    # Detailed ordinary native policy (no experimental cue transformation).
    ev=evaluate(c,{"old":old,"new":new_probe[:3],"fresh":fresh},("native",));assert _identity(c)==post
    quiet=ev["settled"];quiet["protected_witness"].pop("observed_language_records")
    return dict(seed=seed,source_sha256=runtime_source_sha256(),origin_sha=origin_sha,post_sha=post,normalized_sha=normalized,normalization_paths=paths,
        actual_training_ticks=int(c.chemistry.tick)-initial_tick,steps=steps,train_seconds=train_seconds,
        evaluation_seconds=ev["seconds"],evaluation_ticks=ev["physical_ticks"],quiet_sha=data_sha256(quiet),
        native_results=ev["results"],native_results_sha=data_sha256(ev["results"]),own_exact_restored=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("New output required")
    r=run(a.seed)
    with a.out.open("x") as f:json.dump(r,f,separators=(",",":"),allow_nan=False)
    print(r["seed"],r["source_sha256"],r["actual_training_ticks"],r["train_seconds"],r["evaluation_ticks"],r["evaluation_seconds"],r["normalized_sha"],r["native_results_sha"],flush=True)
if __name__=="__main__":main()

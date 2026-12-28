"""Actual native query-preparation theta alignment vs fixed and first-hit.

Same trained owner, first-stage action and source scopes. Only the clock predicts a fresh native query-preparation gate; never a source or target.
"""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_controller_probe import WORLDS,first_digest
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,apply_terminal_margin
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,run_native_retry
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

ARMS=(("none","fixed"),("learned","fixed"),("learned","first_hit"),("learned","phase_aligned"),("eligible","fixed"),("eligible","first_hit"),("eligible","phase_aligned"))

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone()
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,availability)
        bank,admission=fit_bank(c,fit);update=None;selected=[];protected=[]
        if bank is not None:
            X,Y,_,selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            update=apply_terminal_margin(c,policy=TerminalMarginPolicy(max_iterations=8192),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c);next_id=c.encode_text("next")[0]
        rows=[]
        for j in HELD_KEYS:
            for world,v,events in WORLDS:
                cutoff=0 if world=="future" else end
                prompt=f"cuefam{j} corge";res=index.ledger.query(keys[j],valid_at=v,known_at=cutoff)
                expected=res.value if res.status=="known" else None
                arms={}
                for mode,dwell in ARMS:
                    r=run_native_retry(c,index,keys[j],valid_at=v,known_at=cutoff,prompt=prompt,next_token_id=next_id,
                        policy=NativeRetryPolicy(mode=mode,first_events=events,recovery_windows=1,availability=availability,retry_dwell=dwell),
                        anchor_sha256=trained,source_sha256=source,disposable=True)
                    assert _identity(c)==trained
                    arms[mode+"_"+dwell]=r
                assert len({first_digest(r) for r in arms.values()})==1
                for mode in ("learned","eligible"):
                    a=arms[mode+"_fixed"]
                    for dwell in ("first_hit","phase_aligned"):
                        b=arms[mode+"_"+dwell]
                        assert a["disposition"]==b["disposition"] and a["actual_retry_count"]==b["actual_retry_count"]
                        if a["second"]:
                            x,y=a["second"],b["second"]
                            assert x["anchor_before"]==y["anchor_before"] and x["decision"]==y["decision"]
                            assert y["warm"]==x["warm"][:len(y["warm"])]
                rows.append(dict(key=j,world=world,expected=expected,target=None if expected is None else c.encode_text(expected)[0],arms=arms))
        print(seed,None if update is None else update["status"],[(r["key"],r["world"],
            [(k,len(a["second"]["warm"]) if a["second"] else 0,a["outcome"]["raw_output"]) for k,a in r["arms"].items() if k.startswith("learned")]) for r in rows],flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=trained,initial_restored=True,fit=fit,admission=admission,selected=selected,protected=protected,update=update,
                    start_projector=W0.tolist(),projector=W1.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,rows=rows,
                    recovery_windows=1,guard_iterations=8192)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1223,1229,1231]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_QUERY_PHASE_ALIGNMENT",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

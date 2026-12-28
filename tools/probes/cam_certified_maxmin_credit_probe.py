"""Fresh actual native study of certificate-gated source readout max-min credit."""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_native_phase21 import MODULES,MODE,_build_forks
from tools.probes.cam_source_pair_credit_probe import fixture,collect,bank,TRAIN_KEYS,HELD_KEYS
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_source_pair_credit import MODES,SourcePairPolicy,apply_source_pair_credit,proposal
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,apply_certified_maxmin

def run(seed):
    c,*_=_build_forks(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);state=c.export_runtime_state();index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["certified-maxmin",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        fit=[collect(c,index,keys[j],j,w,v,end,terminal=True) for j in TRAIN_KEYS for w,v in (("A",5),("B",15))]
        x,y,t,selected,terminal_selected=bank(c,fit);bank_sha=data_sha256([x,y,t])
        old_W=c.spiking_language_loop.w_projector.detach().clone()
        arms={};admission="admitted";certificate=None
        if not len(x):admission="no_complete_native_source_bound_pair"
        elif not len(t):admission="no_eventful_terminal_witness"
        else:
            try:
                for mode in MODES:proposal(old_W,x,y,t,c.spiking_language_loop.token_to_col[c.eos_token_id],SourcePairPolicy(mode))
            except ValueError as exc:
                if str(exc)!="Degenerate protected source-credit direction":raise
                admission="degenerate_protected_direction"
        for arm in (("ordinary",*MODES,"maxmin") if admission=="admitted" else ("ordinary",)):
            if arm=="maxmin":
                update=apply_certified_maxmin(c,policy=MaxMinPolicy(),X=x,Y=y,T=t,bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
                certificate=update
                if update["actual_projector_atomic_writes"]==0:
                    assert _identity(c)==anchor
                    # No duplicate native run or fabricated treatment outcome.
                    arms[arm]=dict(update=update,projector=c.spiking_language_loop.w_projector.tolist(),evaluation=[],ordinary_reference=True)
                    print(seed,admission,arm,update["status"],"no write",flush=True)
                    continue
            elif arm!="ordinary":
                update=apply_source_pair_credit(c,policy=SourcePairPolicy(arm),x=x,y=y,terminal=t,bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
            else:update=None
            trained_anchor=_identity(c)
            ev=[collect(c,index,key,j,w,v,end,terminal=(w in ("A","B"))) for j,key in enumerate(keys) for w,v in (("A",5),("B",15),("conflict",25),("unknown",35))]
            assert _identity(c)==trained_anchor
            arms[arm]=dict(update=update,projector=c.spiking_language_loop.w_projector.tolist(),evaluation=ev,ordinary_reference=False)
            print(seed,admission,arm,len(selected),len(terminal_selected),[(g,sum(r["free"]["completed_correct"] for r in ev if r["key"] in g and r["expected"] is not None),sum(r["observed"][0]["eventful"] for r in ev if r["key"] in g and r["expected"] is not None)) for g in (TRAIN_KEYS,HELD_KEYS)],flush=True)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        return dict(seed=seed,source_sha256=source,anchor=anchor,train_ticks=end,chronology=chrono,records=records,specs=specs,
            train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,fit=fit,admission=admission,bank_sha256=bank_sha,selected=selected,terminal_selected=terminal_selected,
            start_projector=old_W.tolist(),eos_id=c.eos_token_id,arms=arms,certificate=certificate,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1031,1033,1039]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require unused output, unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CERTIFIED_MAXMIN_CREDIT_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

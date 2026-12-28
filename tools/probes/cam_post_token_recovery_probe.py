"""Fixed certified W, actual native source-bound inference budget comparison.

Reacquire the same physical receiver and choose the least admitted TRAIN
capture budget without using held cases. On the fixed W, compare post-token
per-position caps 1/2/4, first cap 1, total physical continuation cap 5 per
generation. No answer-length oracle or forced EOS. Reference owners
independently reproduce previous W from actual TRAIN capture and fit.
"""
import argparse,gzip,json
from pathlib import Path
import torch
from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_bank_probe import eval_arm
from tools.probes.cam_terminal_capture_recovery_probe import recovery_decision,compare_preterminal
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.research.cam_post_token_recovery import PostTokenRecoveryPolicy
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

CAPS=(1,2,4)
REFERENCE={1283:("standard","cap0"),1463:("alternate_labels","cap1"),1471:("alternate_labels","cap0")}

def prior_reference(seed):
    if seed not in REFERENCE:return None
    path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase115_terminal_capture_repeat_2026-12-28.json.gz"
    buf=gzip.decompress(path.read_bytes());import hashlib
    raw=json.loads(buf);f=next(q for q in raw["fixtures"] if q["seed"]==seed)
    variant,cap=REFERENCE[seed];assert variant==f["fixture_variant"]
    a=f["arms"][cap]
    return dict(sha256=hashlib.sha256(buf).hexdigest(),W0=f["start_projector"],W1=a["projector"],rows=a["rows"],cap=cap)

def select_train(c,index,keys,end,availability,anchor,source,base):
    """Minimum verified TRAIN admission; never access any held key."""
    attempts=[];eligible=[i for i,b in enumerate(base) if b["conditional"][0]["eventful"] and not b["conditional"][1]["eventful"]]
    for cap in (0,1,2):
        if cap and not eligible:break
        fit=list(base);recoveries=[]
        if cap:
            for i in eligible:
                b=base[i]
                other=collect(c,index,keys[b["key"]],b["key"],b["world"],b["valid_at"],b["known_at"],terminal=True,
                    bucket_mode=b["bucket_mode"],events=b["token_events"],policy=availability,retry=b["retry"],recovery_windows=0,
                    terminal_recovery_windows=cap,capture_terminal_delivery=True)
                compare_preterminal(b,other)
                d=recovery_decision(b["conditional"][1],other["conditional"][1]);recoveries.append(dict(index=i,receipt=d,row=other))
                if d["adopted"]:fit[i]=other
        assert _identity(c)==anchor
        bank,admission=fit_bank(c,fit);selected=[];protected=[];update=None
        if bank is not None:
            X,Y,_,selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            if len(T):update=apply_sparse_terminal_margin(c,policy=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4),X=X,Y=Y,T=T,
                    bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        a=dict(cap=cap,fit=fit,admission=admission,selected=selected,protected=protected,update=update,recoveries=recoveries)
        attempts.append(a)
        if update is not None and update["status"] in ("certified_feasible","already_satisfied"):return attempts,cap
        assert _identity(c)==anchor
    return attempts,None

def run(seed,variant):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed,variant=variant)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_split_source",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone();next_id=c.encode_text("next")[0]
        base=collect_split(c,index,keys,TRAIN_KEYS,end,availability,capture_terminal_delivery=True)
        train,chosen=select_train(c,index,keys,end,availability,anchor,source,base)
        W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c);digest=data_sha256(W1)
        prior=prior_reference(seed)
        if prior is not None:
            assert REFERENCE[seed][0]==variant
            assert W0.tolist()==prior["W0"] and W1.tolist()==prior["W1"],"Prior TRAIN projector not reproduced"
        arms={}
        for cap in CAPS:
            rows=eval_arm(c,index,keys,end,availability,trained,next_id,post_token_recovery=PostTokenRecoveryPolicy(cap,5))
            assert _identity(c)==trained and data_sha256(c.spiking_language_loop.w_projector)==digest
            arms[f"cap{cap}"]=dict(rows=rows,post_cap=cap,total_cap=5)
            if cap==1 and prior is not None:
                for a,b in zip(rows,prior["rows"],strict=True):
                    assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
                    for name in a["arms"]:
                        x,y=a["arms"][name],b["arms"][name]
                        assert x["disposition"]==y["disposition"] and x["outcome"]==y["outcome"] and x["physical_ticks"]==y["physical_ticks"]
                        for stage in ("first","second"):
                            q,r=x[stage],y[stage]
                            if q is None:assert r is None;continue
                            # Archived JSON converts native tuples to lists.
                            # Compare exact serialized payload, no suppressed fields.
                            for k in ("warm","decision","cues"):
                                assert json.loads(json.dumps(q[k],allow_nan=False))==r[k],(seed,a["key"],a["world"],name,stage,k)
                            fa,fb=q["free"],r["free"]
                            for k in ("decision_ids","surface_ids","observed_output","finish_reason","learned_eos","eventless_decisions","physical_ticks"):
                                assert fa[k]==fb[k]
                            for u,v in zip(fa["raw_decisions"],fb["raw_decisions"],strict=True):
                                assert json.loads(json.dumps({k:z for k,z in u.items() if k!="frame_sha256"},allow_nan=False))==v,(seed,a["key"],a["world"],name,stage,"raw")
                            for k in ("extra_ticks_used","extra_windows_used"):assert fa["recovery"][k]==fb["recovery"][k]
            print(seed,variant,"post_cap",cap,"train_cap",chosen,"certificate",None if train[-1]["update"] is None else train[-1]["update"]["status"],
                   "held",[(r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"],r["arms"]["learned_phase_aligned"]["outcome"]["finish_reason"]) for r in rows],flush=True)
        return dict(seed=seed,fixture_variant=variant,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=trained,pre_fit_anchor=anchor,initial_restored=True,start_projector=W0.tolist(),projector=W1.tolist(),projector_sha256=digest,
                    eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,train_attempts=train,chosen_train_cap=chosen,
                    prior_reference=None if prior is None else dict(sha256=prior["sha256"],cap=prior["cap"],same_projector=True,same_reference_cap1=True),arms=arms)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.fixture_variant)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_FIXED_W_POST_TOKEN_RECOVERY",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

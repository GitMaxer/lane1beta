"""Larger actual native CE with fixed observed old-feature protected margin floors."""
import argparse,json
import torch
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,inventory,evaluate
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase66 import build_scaled
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_historic_margin import historical_margin_trial,historical_gaps
from ziwago.research.cam_blind_gain import blind_gain_trial,shuffled_ratios
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def step_wave(c,make,indices,wave_idx,anchor,source,plan,mode,bank,seed,donor):
    pairs=make();m=training_manifest(pairs,MODULES,wave_idx,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(c.chemistry.tick)
    with yoked_training_trial(c,mode="active",positions=positions,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical,training_transport_trial(
        c,policy=POLICIES["native"],train_pairs=pairs,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries,fork_training_trial(
        c,policy=ForkCreditPolicy(0.,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit:
        if mode.startswith("blind"):
            scope=blind_gain_trial(c,mode=mode,ratios=tuple(donor["shuffled_ratios"]),constant=donor["constant"],donor_sha256=data_sha256(donor),
                anchor_sha256=anchor,source_sha256=source,training_sha256=m,disposable=True)
        else:scope=historical_margin_trial(c,mode=mode,anchor_sha256=anchor,source_sha256=source,training_sha256=m,bank_sha256=bank,seed=seed,disposable=True)
        with scope as steps:result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave_idx,training_modules=MODULES)
    return dict(manifest=m,physical_ticks=int(c.chemistry.tick)-start,updates=result["spiking_token_updates"],query_receipts=queries,
        physical_receipts=physical,credit_receipts=credit,steps=steps)

def run(seed,modes,donor=None):
    c,old=build_scaled(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,1,"cam_scaled_historic_margin_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train=capture_wave(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();anchor=data_sha256(state);bank=data_sha256(c.spiking_language_loop.cam_event_replay_bank);baseline=evaluate(c,{"old":old},("native",),max_seconds=600.)
        make,indices=curriculum(c,wave[:4],1,"cam_scaled_historic_margin_new")
        pilot,plan=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,anchor);arms={}
        for mode in modes:
            t=step_wave(c,make,indices,2,anchor,source,plan,mode,bank,seed,donor);_same_exposure(pilot,t)
            if mode.startswith("blind"):
                # Only after scope exit: offline historical fixed-feature
                # evaluation on the actual old source bank.
                loop=c.spiking_language_loop;oldbank=loop.cam_event_replay_bank
                assert data_sha256(oldbank)==bank
                X=torch.stack([r["feature"] for r in oldbank]);y=torch.tensor([loop.token_to_col[r["target"]] for r in oldbank]);W0=torch.tensor(t["steps"]["start_W"],dtype=torch.float32)
                def margins(W):return historical_gaps(X,W,y).masked_fill(torch.arange(W.shape[1])[None,:]==y[:,None],float("inf")).min(dim=1).values.tolist()
                before=margins(W0);after=margins(loop.w_projector)
                t["steps"]["history_diagnostic"]=dict(bank_sha256=bank,initial_margins=before,end_margins=after,eligible=[i for i,v in enumerate(before) if v>1e-5])
            evaluated=evaluate(c,{"old":old,"new_train_probe":new_probe[:2],"fresh":fresh},("native",),max_seconds=600.)
            arms[mode]=dict(training=t,evaluation=evaluated)
            print(seed,mode,len(t["steps"]["rows"]),sum(x["actual_gain"]==0 for x in t["steps"]["rows"]),sum(x["applied_norm"] for x in t["steps"]["rows"]),
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            restore(state,anchor)
        return dict(seed=seed,geometry=dict(columns=4,neurons_per_column=256,top_k=2),source_sha256=source,old_training=old_train,old_baseline=baseline,new_pilot=pilot,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def donor_from_dev(rows):
    assert [r["seed"] for r in rows]==[811,813]
    ratios=[];n_sum=g_sum=0.
    for r in rows:
        native=r["arms"]["native"]["training"]["steps"]["rows"];guard=r["arms"]["random"]["training"]["steps"]["rows"]
        n_sum+=sum(x["applied_norm"] for x in native);g_sum+=sum(x["applied_norm"] for x in guard)
        ratios.extend(float(x["actual_gain"]/x["native_gain"]) if x["native_gain"]>0 else 0. for x in guard)
    locked=shuffled_ratios(tuple(ratios),1737)
    return dict(dev_seeds=[811,813],source_sha256=rows[0]["source_sha256"],raw_ratios=ratios,shuffled_ratios=list(locked),shuffle_seed=1737,
                native_applied_norm_sum=n_sum,guard_applied_norm_sum=g_sum,constant=min(1.,g_sum/max(n_sum,1e-30)))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[821,823,827]);p.add_argument("--dev",action="store_true");p.add_argument("--donor",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded native seeds and output")
    if a.dev:
        rows=[run(s,("native","random")) for s in (811,813)];donor=donor_from_dev(rows)
        data=dict(status="DEV_ONLY_SCALED_HISTORIC_GAIN_DONOR",fixtures=rows,donor=donor)
    else:
        if a.donor is None or any(s in (811,813) for s in a.seeds):p.error("Frozen dev donors and disjoint test seeds required")
        d=json.loads(a.donor.read_text());donor=d["donor"];assert donor==donor_from_dev(d["fixtures"])
        assert donor["source_sha256"]==runtime_source_sha256()
        rows=[run(s,("native","random","vulnerable","all","blind_const","blind_shuffle"),donor) for s in a.seeds]
        data=dict(status="ACTUAL_SCALED_NATIVE_HISTORICAL_MARGIN_WITH_BLIND_CONTROLS",fixtures=rows,donor=donor)
    with a.out.open("x") as f:json.dump(dict(**data,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

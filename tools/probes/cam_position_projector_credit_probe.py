"""Paired native W0 acquisition: position-weighted projector SGD, fixed exposure."""
import argparse,gzip,json
from pathlib import Path
import torch

from tools.probes.cam_temporal_coverage_credit_probe import (
    fixture, collect_train, fit_bank, POLICY, WORLDS, TRAIN_KEYS, HELD_KEYS)
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_staged_source_credit_probe import capture_rows
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest,plan_from_pilot,PROJECTOR_MODES
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import apply_sparse_terminal_margin
from ziwago.research.cam_staged_source_credit import train_guard
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def margins(rows,eos):
    result={}
    for r in rows:
        for i,x in enumerate(r["conditional"]):
            if not x["eventful"]:continue
            t=r["target"] if i==0 else eos
            z=x["logits"];col=x["vocab"].index(t)
            result[(r["key"],r["world"],i)]=z[col]-max(a for k,a in enumerate(z) if k!=col)
    return result


def run(seed,variant,*,modes=PROJECTOR_MODES):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed,variant)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256()
    m=training_manifest(pairs,MODULES,1,MODE);positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1))
    eos=c.eos_token_id;halt=c.encode_text("halt")[0];next_id=c.encode_text("next")[0]
    avail=AvailabilityPolicy("epistemic_split_source",1.)
    loop=c.spiking_language_loop;initial_W=loop.w_projector.detach().clone();vocab=list(loop.token_ids)
    def restore(state=origin,anchor=init):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
    def wave(mode,plan=None):
        with yoked_training_trial(c,mode=mode,positions=positions,training_sha256=m,anchor_sha256=init,source_sha256=source,disposable=True,plan=plan) as physical,training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=m,anchor_sha256=init,source_sha256=source,disposable=True) as queries,episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=m,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        return dict(physical=physical,queries=queries,chronology=chrono,ticks=int(c.chemistry.tick),updates=r["spiking_token_updates"],
            owner=_identity(c),W=c.spiking_language_loop.w_projector.detach().clone().tolist())
    try:
        pilot=wave("observe");plan=plan_from_pilot(pilot["physical"],m);restore()
        arms={};states={};base_protected=None;base_selected=None;base_margins=None
        for mode in modes:
            training=wave(mode,plan);anchor=_identity(c);end=int(c.chemistry.tick)
            assert training["ticks"]==pilot["ticks"]
            assert [r["frame_tick_ids"] for r in training["physical"]]==[r["frame_tick_ids"] for r in pilot["physical"]]
            if mode=="projector_native":
                print("pilot parity",training["owner"]==pilot["owner"],training["W"]==pilot["W"],
                    float((torch.tensor(training["W"])-torch.tensor(pilot["W"])).abs().max()),flush=True)
                assert training["W"]==pilot["W"]
                assert all(a["source_frame_sha256"]==b["source_frame_sha256"] for a,b in zip(training["physical"],pilot["physical"],strict=True))
            index=bind_native_versions(c,pairs,dec,training["chronology"],anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-temporal-coverage-v1",seed,m]),disposable=True)
            assert len(index.bindings)==40
            binding=[dict(record_id=b.record.record_id,episode_id=b.episode_id,address_id=b.address_id,payload_sha256=b.payload_sha256,chronology=b.chronology) for b in index.bindings]
            w0=c.spiking_language_loop.w_projector.detach().clone();state=c.export_runtime_state()
            fit=collect_train(c,index,keys,end,avail);bank,admission=fit_bank(c,fit)
            selected=[];protected=[]
            if bank is not None:X,Y,T,selected,protected=bank
            observed=margins(fit,eos)
            if mode=="projector_native":
                base_selected=selected;base_protected=protected;base_margins=observed
            missing=[i for i in base_protected if i not in protected]
            incomplete=selected!=base_selected or len(protected)!=18 or len(selected)!=54
            pre=None
            cert=None;candidate=None;post=None;guard=None;cross_fail=[];status="missing_full_comparable_train_bank"
            if bank is not None and not incomplete and not missing:
                cert=apply_sparse_terminal_margin(c,policy=POLICY,X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                w1=c.spiking_language_loop.w_projector.detach().clone();candidate=w1.tolist();status=cert["status"]
                if status in ("certified_feasible","already_satisfied"):
                    # Same cross-arm lower floor from original natural EOS plus
                    # the candidate's own native certificate, never drop a row.
                    ei=vocab.index(eos)
                    for i,x in zip(protected,T,strict=True):
                        z=x@w1;floor=max(.15,.5*base_margins[i])
                        value=float(z[ei]-torch.cat((z[:ei],z[ei+1:])).max())
                        if value<floor-1e-6:cross_fail.append(dict(row=i,margin=value,floor=floor))
                    if cross_fail:status="rejected_original_eos_floor"
                    else:
                        a1=_identity(c);candidate_state=c.export_runtime_state()
                        restore(state,anchor)
                        pre=capture_rows(c,index,keys,end,avail,anchor,TRAIN_KEYS,train_only=True,worlds=WORLDS)
                        restore(candidate_state,a1)
                        post=capture_rows(c,index,keys,end,avail,a1,TRAIN_KEYS,train_only=True,worlds=WORLDS)
                        guard=train_guard(pre,post,eos,halt,next_id,expanded=True)
                        status="admitted_train_guard" if guard["admitted"] else "rejected_train_guard"
                        if guard["admitted"]:states[mode]=(c.export_runtime_state(),a1,index)
                restore(state,anchor)
            arms[mode]=dict(training=training,bindings=binding,anchor=anchor,fit=fit,admission=admission,
                selected=selected,protected=protected,missing_original_guards=missing,complete_comparable_bank=not incomplete and not missing,
                start_projector=w0.tolist(),train_before=pre,certificate=cert,candidate_projector=candidate,train_after=post,
                guard=guard,original_floor_failures=cross_fail,status=status,held_W0=None,held_candidate=None)
            states[mode+"_W0"]=(state,anchor,index)
            print(seed,mode,"ticks",end,"updates",training["updates"],"fit",len(selected),"T",len(protected),"missing",len(missing),"status",status,flush=True)
            restore()
        # All candidate decisions have now been made using TRAIN only.
        for mode,a in arms.items():
            state,anchor,index=states[mode+"_W0"];restore(state,anchor)
            a["held_W0"]=capture_rows(c,index,keys,a["training"]["ticks"],avail,anchor,HELD_KEYS,worlds=WORLDS)
            if mode in states:
                state,anchor,index=states[mode];restore(state,anchor)
                a["held_candidate"]=capture_rows(c,index,keys,a["training"]["ticks"],avail,anchor,HELD_KEYS,worlds=WORLDS)
            restore()
        return dict(seed=seed,variant=variant,geometry=[4,256,2],source_sha256=source,initial_anchor=init,initial_projector=initial_W.tolist(),vocab=vocab,
                    eos_id=eos,halt_id=halt,retry_id=next_id,manifest=m,specs=specs,pilot=pilot,arms=arms,initial_restored=True)
    finally:restore()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.variant)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_POSITION_PROJECTOR_CREDIT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

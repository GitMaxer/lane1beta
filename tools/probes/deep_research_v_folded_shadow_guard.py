#!/usr/bin/env python3
"""Actual native shadow folded winner with checked immutable exclusive owner guard."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,TrainingCapture,feature_coordinates,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
from ziwago.research.folded_shadow import FoldedShadowPlan
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

@torch.no_grad()
def negative(core,p,key,split):
    before=data_sha256(core.export_runtime_state());loop=core.spiking_language_loop
    with observe_features(core) as observed:r=run_native_generation_probe(core,[GenerationCase(key,key,p,("__unknown_training__",))],max_tokens=1)
    if len(observed)!=1 or not r["observed_rollout_receipts_verified"] or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual negative feature receipt missing")
    v=observed[0]
    if not v["eventful"]:return None,dict(prompt=p,ticks=r["physical_ticks"],eventful=False)
    c=TrainingCapture(key,key,split,data_sha256((p,before,r["rows"][0]["observed_receipt_sha256"])),tuple(loop.token_ids),feature_coordinates(loop),v["feature"][None].clone(),torch.tensor([core.eos_token_id]),1,r["physical_ticks"],0)
    w=torch.ones(1,dtype=torch.float64)
    return (c,w,receipt(c,w)),dict(prompt=p,ticks=r["physical_ticks"],eventful=True,feature_sha=data_sha256(v["feature"]))
def metrics(report):
    result={}
    for kind in ("old","new","wrong_context","unknown_object","object_only"):
        v=[r for r in report["rows"] if r["case_id"].endswith(":"+kind)]
        known=kind in ("old","new")
        result[kind]=dict(n=len(v),exact=sum(r["completed_exact"] for r in v) if known else None,immediate_eos=sum(r["immediate_eos"] for r in v),learned_eos=sum(r["learned_eos"] for r in v))
    return result
@torch.no_grad()
def shadow(core,ledger,tests,folded,prior=None):
    loop=core.spiking_language_loop;w=folded.materialize()
    t=time.perf_counter_ns();plan=FoldedShadowPlan(ledger);compile_ns=time.perf_counter_ns()-t
    if not torch.equal(plan.folded.materialize(),w):raise RuntimeError("exact folded shadow W parity")
    t=time.perf_counter_ns();fast=FoldedShadowPlan(ledger,fast_owner_guard=True);fast_compile_ns=time.perf_counter_ns()-t
    if not fast.guard.fast:raise RuntimeError("actual owner lacks fast version counters")
    if prior is not None and prior.current(ledger):raise RuntimeError("stale shadow admitted")
    with observe_features(core) as obs:report=score_closed_loop(core,tuple(tests),max_tokens=3)
    events=[z for z in obs if z["eventful"]];x=torch.stack([z["feature"] for z in events]);tokens=[z["winner"] for z in events]
    t=time.perf_counter_ns();records=plan.observe(ledger,x,tokens);shadow_ns=time.perf_counter_ns()-t
    t=time.perf_counter_ns();accelerated=fast.observe(ledger,x,tokens);guard_ns=time.perf_counter_ns()-t
    if accelerated!=records:raise RuntimeError("checked guard altered shadow receipts")
    t=time.perf_counter_ns();native=torch.stack([(v@w) for v in x]);dense_ns=time.perf_counter_ns()-t
    if [loop.token_ids[int(i)] for i in native.argmax(1)]!=tokens:raise RuntimeError("native raw winner/layout mismatch")
    fallback=[i for i,z in enumerate(records) if z["fallback"]]
    t=time.perf_counter_ns()
    if fallback:
        raw=torch.stack([x[i]@w for i in fallback]);ys=raw.argmax(1)
        if [loop.token_ids[int(j)] for j in ys]!=[tokens[i] for i in fallback]:raise RuntimeError("actual raw fallback mismatch")
    fallback_ns=time.perf_counter_ns()-t
    for i,r in enumerate(records):
        if r["probability_bounds"] is not None:
            prob=float(native[i].double().softmax(0)[native[i].argmax()])
            if not r["probability_bounds"][0]<=prob<=r["probability_bounds"][1]:raise RuntimeError("probability interval fail")
    return report,fast,dict(guard_ns=guard_ns,fast_compile_ns=fast_compile_ns,fast_versions=fast.guard.fast,events=len(events),certified=sum(r["certified"] for r in records),fallback=len(fallback),eventless=len(obs)-len(events),compile_ns=compile_ns,shadow_ns=shadow_ns,dense_ns=dense_ns,materialized_fallback_ns=fallback_ns,certificate_bytes=plan.certificate.tensor_bytes(),folded_bytes=folded.tensor_bytes(),stale_prior_refused=prior is not None,records=records,execution_permitted=False)

@torch.no_grad()
def run(path,f):
    seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-negative-ledger-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;facts=list(zip(objects,VALUES));stages=[];all_caps=[];ledger=None
            tests=[]
            for j,(o,v) in enumerate(facts):
                expected=tuple(core.encode_text(v))+(core.eos_token_id,)
                tests.append(SequenceCase(f"{seed}:{j}:"+("old" if j<4 else "new"),f"{seed}:{j}:known",paraphrase(context,o),"old_holdout" if j<4 else "new_holdout",expected))
            for j,(o,v) in enumerate((facts[0],facts[1],facts[4],facts[5])):
                expected=tuple(core.encode_text(v))+(core.eos_token_id,)
                for kind,p in (("wrong_context",source("airport",o)),("unknown_object",source(context,("spoon","vase","towel","pencil")[j])),("object_only",f"What is the assigned code for the {o}?")):
                    tests.append(SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected))
            prior=None
            for wave,subset in enumerate((facts[:4],facts[4:]),1):
                pairs=[];cases=[]
                for j,(o,v) in enumerate(subset):
                    p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                    pairs.append(TokenizedDialogPair("native-context-address",q,y));cases.append(SequenceCase(f"{seed}:wave{wave}:{j}",f"{seed}:wave{wave}:{j}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,)))
                start=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-start
                core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);stock=loop.w_projector.detach().clone();caps=[];rec=[];neg=[]
                for c in cases:
                    a,r=capture_teacher_positions(core,c);rec.append(r)
                    if len(a.features):
                        w=torch.where(a.targets==core.eos_token_id,.25,1.).double();caps.append((a,w,receipt(a,w)))
                for j,(o,v) in enumerate(subset):
                    prompts=[source("clinic" if j%2==0 else "warehouse",o),f"Tell me the code for the {o}."]
                    if j<2:prompts.append(source(context,("helmet","wallet","glove","radio")[(wave-1)*2+j]))
                    for p in prompts:
                        z,r=negative(core,p,f"{seed}:neg:{wave}:{len(neg)}","old_train" if wave==1 else "new_train");neg.append(r)
                        if z is not None:caps.append(z)
                if ledger is None:ledger=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01)
                all_caps.extend(caps);folded=ledger.revise(add=tuple(caps),expected_sha256=ledger.sha256())
                blob=pack(ledger);sha=hashlib.sha256(blob).hexdigest();r=restore(blob,vocab,feature_coordinates(loop),sha)
                if r.sha256()!=ledger.sha256() or not torch.equal(r.solve().materialize(),folded.materialize()):raise RuntimeError("native negative archive continuation mismatch")
                ledger=r;x=torch.cat([c.features for c,w,r in all_caps]);y=torch.cat([c.targets for c,w,r in all_caps]);ww=torch.cat([w for c,w,r in all_caps])
                dense=folded.materialize();ref=fit_weighted(x,y,vocab,weights=ww,ridge=.01);err=float((dense-ref).abs().max())
                if err>1e-6:raise RuntimeError("weighted negative folded reference")
                loop.w_projector.copy_(dense);report,prior,shadow_receipt=shadow(core,ledger,tests,folded,prior);loop.w_projector.copy_(stock)
                stages.append(dict(wave=wave,native_training_ticks=ticks,native_updates=stat["spiking_token_updates"],teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),negative_ticks=sum(v["ticks"] for v in neg),negative_receipts=neg,archive_bytes=len(blob),folded_bytes=folded.tensor_bytes(),row_state=ledger.report(),weight_delta=err,raw=report,shadow=shadow_receipt))
                print(seed,wave,metrics(report),flush=True)
            removed=next(z for z in all_caps if ":neg:" in z[0].case_id);before=ledger.sha256()
            try:ledger.revise(retract=((removed[0].case_id,"0"*64),),expected_sha256=before)
            except ValueError:pass
            else:raise RuntimeError("wrong negative retraction admitted")
            folded=ledger.revise(retract=((removed[0].case_id,removed[2]),),expected_sha256=ledger.sha256())
            keep=[z for z in all_caps if z[0].case_id!=removed[0].case_id]
            clean=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01);rebuilt=clean.revise(add=tuple(keep),expected_sha256=clean.sha256())
            dense=folded.materialize();err=float((dense-rebuilt.materialize()).abs().max())
            if err:raise RuntimeError("exact negative source retraction mismatch")
            loop.w_projector.copy_(dense);report,prior,shadow_receipt=shadow(core,ledger,tests,folded,prior);loop.w_projector.copy_(stock)
            stages.append(dict(wave="retract_negative",retracted_source=removed[0].case_id,folded_bytes=folded.tensor_bytes(),row_state=ledger.report(),weight_delta=err,raw=report,shadow=shadow_receipt))
            return dict(seed=seed,vocab=len(vocab),stages=stages)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s=dict(seed=r["seed"],vocab=r["vocab"],stages=[dict(**{k:v for k,v in x.items() if k not in ("raw","negative_receipts","shadow")},metrics=metrics(x["raw"]),actual_free_ticks=x["raw"]["physical_ticks"],shadow={k:v for k,v in x["shadow"].items() if k!="records"}) for x in r["stages"]],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()

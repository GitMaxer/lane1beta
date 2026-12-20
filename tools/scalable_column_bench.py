"""Time complete teacher waves with real neurons, synaptic plasticity and BPE.

CPU and accelerator runs are separate processes. The CPU sidecar contains
only post-wave tensors and observations for parity, never a restore payload.
"""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--check-reference",action="store_true",
                        help="Check an earlier CPU reference without replacing it")
    parser.add_argument("--width",type=int,default=1024)
    parser.add_argument("--columns",type=int,default=3)
    parser.add_argument("--pairs",type=int,default=2)
    parser.add_argument("--wake-recovery",action="store_true")
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--host-matvec",action="store_true",help="control only the PDSR reduction order")
    projection.add_argument("--host-path",choices=("w_rec","w_fb"),help="isolate one family of reductions")
    projection.add_argument("--fp64-probe",action="store_true",help="diagnose device dot-product rounding")
    projection.add_argument("--ordered",action="store_true",help="checked four-lane FP32 CUDA reduction")
    parser.add_argument("--trace-projections",action="store_true",help="compare reduced drive before the membrane")
    parser.add_argument("--mode",choices=("coincidence","population"),default="coincidence")
    parser.add_argument("--source",type=Path,default=io.voice.ROOT/"data/hf/dolly15k/databricks-dolly-15k.jsonl")
    parser.add_argument("--profile",type=Path,help="paired role-product profile, fixes the body and vocabulary")
    parser.add_argument("--lessons",type=Path,help="JSON of supervised training pairs for the paired profile")
    args = parser.parse_args()
    cuda = args.device=="cuda"
    if bool(args.profile)!=bool(args.lessons):
        parser.error("--profile and --lessons must be used together")
    if not cuda and (args.host_path or args.host_matvec or args.fp64_probe or args.ordered):
        parser.error("Host reduction controls require a CUDA run")
    if args.fp64_probe and not args.trace_projections:
        parser.error("FP64 probe needs projection traces")
    if args.reference.exists() != (cuda or args.check_reference):
        parser.error("Use a new CPU reference or an existing file for --check-reference or CUDA")
    if os.name == "nt":
        io.verify_job()
    import numpy as np
    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago.cortex.column_accelerator import resident_synapses
    from ziwago.core.synapse import GenesisSynapse
    from scalable_reduce import device_for
    import json
    device = device_for(args.device)
    cfg = dict(seed=42,width=args.width,columns=args.columns,representation=args.mode,
               recovery=6,first_event=True)
    if args.profile:
        profile=io.load(args.profile)
        cfg=profile["cfg"]
        if profile["format"]!="mesh-voice-paired-1" or cfg.get("onset_code") not in ("role-product","scene-continuity"):
            raise ValueError("This path expects paired role calibration")
    np.random.seed(cfg["seed"])
    body = io.voice.build(cfg)
    moe = body.moe_cortex
    loop = body.spiking_language_loop
    pairs = []
    if args.profile:
        io.voice.restore(body,profile,"native")
        for prompt,response in io.voice.read(args.lessons)[:args.pairs]:
            pairs.append(TokenizedDialogPair("paired",body.encode_text(prompt),body.encode_text(response)))
    else:
        loop.ensure_tokens(sorted(body._id_to_token_raw))
        with args.source.open(encoding="utf-8") as src:
            for line in src:
                row = json.loads(line)
                if row.get("context") or len(row["response"])>60:
                    continue
                x,y = body.encode_text(row["instruction"]),body.encode_text(row["response"])
                if 2 <= len(y) <= 10 and len(x)<=32:
                    pairs.append(TokenizedDialogPair("dolly15k",x,y))
                    if len(pairs)==args.pairs:
                        break
    if not pairs or len(pairs)!=args.pairs:
        raise ValueError("Missing teacher examples")
    synapses = [getattr(c,k) for c in moe.columns for k in ("w_rec","w_fb")]
    source = dict(body=io.voice.frozen(body),cfg=cfg,vocabulary=len(loop.token_ids),
                  recovery=cfg["recovery"] if args.wake_recovery else 0,
                  source=io.digest(args.lessons or args.source),pairs=len(pairs),
                  weights=io.voice.fingerprint(*(s.w_slow for s in synapses)))
    if args.profile:
        source["profile"]=io.digest(args.profile)
    io.voice.record(stage="init",**source)
    history, responses, waves = [], [], []
    raw_step, raw_learn = type(moe).step, type(loop).learn
    from ziwago.cognition.language import role_product, partner_trace
    raw_product_credit=role_product.product_credit
    role_calls=[]
    scene_calls=[]
    original_scene_credit=partner_trace.scene_credit

    def trace_scene(features,trace,gate,credit):
        returned=original_scene_credit(features,trace,gate,credit)
        scene_calls.append((float(trace.norm()),float(credit[516:].norm()),
                            float((returned-credit[:516]).norm())))
        return returned

    def trace_role(u,basis,credit):
        d=raw_product_credit(u,basis,credit)
        role_calls.append((float(credit.norm()),float(d.norm())))
        return d
    projections = []
    routes = {s: i for i,s in enumerate(synapses)}
    original_drive = GenesisSynapse.drive_pdsr

    def trace_drive(self,*a,**kw):
        if self in routes:
            fn = kw.get("host_projection")
            def observe(x,w):
                if args.fp64_probe:
                    result = (x.double() @ w.double().t()).to(x)
                else:
                    result = fn(x,w) if fn else x @ w.t()
                projections.append(dict(frame=len(history),owner=routes[self],shape=list(w.shape),
                                        input=x.clone(),drive=result.clone()))
                return result
            kw["host_projection"] = observe
        return original_drive(self,*a,**kw)

    def trace_step(self,*a,**kw):
        out = raw_step(self,*a,**kw)
        frame = out.zone_event_frames[-1]
        history.append(dict(t=frame.tick_id,active=list(out.active_expert_ids),
                            raster=frame.spikes_by_zone.clone(),winners=frame.mesh_final_source.clone(),
                            activity=frame.mesh_activity.clone(),l5=out.combined_l5_drive.clone()))
        return out

    def trace_credit(self,out,target,*a,**kw):
        features = self.last_features.clone()
        result = raw_learn(self,out,target,*a,**kw)
        responses.append(dict(ticks=list(self.last_mesh_vector_tick_ids),token=int(target),
                              fresh=bool(self.last_spike_nonzero),updated=bool(result["updated"]),
                              features=features))
        return result

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    hook = patch.object(GenesisSynapse,"drive_pdsr",trace_drive) if args.trace_projections else nullcontext()
    role_hook=patch.object(role_product,"product_credit",trace_role) if args.profile else nullcontext()
    scene=args.profile and cfg.get("onset_code")=="scene-continuity"
    scene_hook=patch.object(partner_trace,"scene_credit",trace_scene) if scene else nullcontext()
    with torch.no_grad(),hook,role_hook,scene_hook,patch.object(type(moe),"step",trace_step),patch.object(type(loop),"learn",trace_credit):
        session = (resident_synapses(moe.columns,device,host_matvec=args.host_matvec,
                    host_paths=(args.host_path,) if args.host_path else None,
                    ordered=args.ordered) if cuda else nullcontext({}))
        sync()
        start = time.perf_counter()
        with session as stats:
            if not all(s.w_slow.device==device and s.u_syn.device==device for s in synapses):
                raise ValueError("Unexpected device")
            sync()
            staged = time.perf_counter()
            for i, pair in enumerate(pairs):
                index = len(responses)
                t0 = body.chemistry.tick
                before = time.perf_counter()
                result = body.train_wave_with_neuromodulator_reward(
                    [pair],wave_idx=i+1,mesh_recovery_extra_windows=source["recovery"],
                    query_preparation_mode=cfg.get("query_preparation_mode","native"))
                sync()
                dt = time.perf_counter()-before
                if body.chemistry.tick!=moe.global_clock_tick:
                    raise ValueError("Unsynchronized clocks")
                wave = dict(idx=i,ticks=body.chemistry.tick-t0,seconds=dt,targets=len(responses)-index,
                            recovered=result["spiking_recovered_tokens"],
                            extra=result["spiking_recovery_extra_windows"],
                            updates=result["spiking_token_updates"],fresh=result["spiking_mesh_winner_tokens"],
                            mesh=result["synaptic_mesh_update_norm_sum"])
                io.voice.record(stage="wave",**wave)
                waves.append(wave)
            end = time.perf_counter()
        sync()
        done = time.perf_counter()
    if not all(s.w_fast.device.type=="cpu" for s in synapses):
        raise ValueError("Missing host writeback")
    if args.ordered and (not stats["ordered_matvecs"] or stats["host_matvecs"]):
        raise RuntimeError("Ordered projection was not isolated")
    state = {f"{i}.{key}":getattr(s,key) for i,s in enumerate(synapses)
             for key in ("w_slow","w_fast","u_syn","eligibility","tag","z_pre","z_post",
                         "r_err","r_pre","spine_age","spine_health","si_omega")}
    mesh=moe.synaptic_mesh
    state.update(E=loop.mesh_vector_encoder,T=loop.temporal_encoder,
                 Z=mesh.zone_connection_weights,R=mesh.recurrent_connection_weights)
    # Compare every changed row/column of the output projection, including the
    # tail of the vocabulary, without storing a second dense W in the report.
    state["W"] = loop.w_projector
    if args.profile:
        state["role_credit"]=torch.tensor(role_calls,dtype=torch.float64).reshape(-1,2)
        io.voice.record(stage="onset_credit",norms=role_calls,
                        changed_W=io.voice.fingerprint(state["W"])!=profile["projector_sha"],
                        changed_body=io.voice.frozen(body)!=source["body"])
        if not role_calls or not any(c>0 and d>0 for c,d in role_calls):
            raise RuntimeError("No transmitted role credit")
    if scene:
        state["scene_credit"]=torch.tensor(scene_calls,dtype=torch.float64).reshape(-1,3)
        io.voice.record(stage="scene_credit",trace_extension_returned=scene_calls)
        if not any(t>0 and e>0 and d>0 for t,e,d in scene_calls):
            raise RuntimeError("No transmitted continuation credit")
    io.voice.record(stage="run",device=args.device,fp64_probe=args.fp64_probe,
                    enter=staged-start,wake=end-staged,exit=done-end,
                    total=done-start,ticks=len(history),spikes=sum(int(f["raster"].sum()) for f in history),
                    active=[h["active"] for h in history],credits=len(responses),
                    updated=sum(r["updated"] for r in responses),
                    fast_norm=[float(s.w_fast.norm()) for s in synapses],
                    peak_cuda=torch.cuda.max_memory_allocated() if cuda else 0,**{"residency":stats})
    for p in projections:
        p["input"],p["drive"] = p["input"].cpu(),p["drive"].cpu()
    if args.trace_projections:
        if not projections:
            raise RuntimeError("Did not observe PDSR")
        for owner in (0,1):
            part = [r for r in projections if r["owner"]%2 == owner]
            io.voice.record(stage="projection",path=("w_rec","w_fb")[owner],calls=len(part),
                            block_bytes=sum(4*r["shape"][0]*r["shape"][1]+r["input"].nbytes for r in part))
    if not cuda and not args.check_reference:
        io.atomic(args.reference,dict(source=source,ticks=history,responses=responses,state=state,waves=waves,
                                     projections=projections))
        return
    ref = io.load(args.reference)
    if ref["source"]!=source:
        raise ValueError("Mismatched paired source")
    errors, worst = [], {}

    def compare(key, left, right, exact=False):
        if not torch.is_tensor(left):
            if left!=right:
                errors.append(key)
            return
        if left.shape!=right.shape:
            errors.append(key)
            return
        if exact:
            if not torch.equal(left,right):
                errors.append(key)
            return
        for x,y in zip(left.split(16),right.split(16),strict=True):
            diff = (x-y).abs()
            worst[key] = max(worst.get(key,0.),float(diff.max()))
            if not torch.all(diff <= 1e-5 + 1e-4*y.abs()):
                errors.append(key)
                break

    if args.trace_projections:
        saved = ref.get("projections")
        if not saved or len(projections)!=len(saved):
            errors.append("projection_count")
        first = {}
        for j,(left,right) in enumerate(zip(projections,saved or [])):
            for key in ("owner","frame","shape"):
                compare("projection_"+key,left[key],right[key])
            for key in ("input","drive"):
                name = ("rec_" if right["owner"]%2==0 else "fb_")+key
                v,w=left[key],right[key]
                compare(name,v,w)
                if name not in first and v.shape==w.shape and not torch.equal(v,w):
                    first[name]=dict(call=j,owner=left["owner"],frame=left["frame"],
                        shape=left["shape"],diff=float((v-w).abs().max()),
                        inputs_match=torch.equal(left["input"],right["input"]))
        io.voice.record(stage="projection_drift",first=first)
    for kind,actual in (("ticks",history),("responses",responses)):
        if len(actual)!=len(ref[kind]):
            errors.append(kind)
        for left,right in zip(actual,ref[kind]):
            for k in left:
                compare(k,left[k],right[k],k in ("raster","winners"))
    for name,value in state.items():
        compare(name,value,ref["state"][name])
    io.voice.record(stage="parity",errors=sorted(set(errors)),maximum=worst,
                    reference=io.digest(args.reference),ticks=len(history),credits=len(responses))
    if errors:
        raise RuntimeError("CPU and accelerator diverged")


if __name__=="__main__":
    main()

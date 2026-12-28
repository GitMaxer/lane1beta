#!/usr/bin/env python3
"""V165 native resource clock lifecycle with bounded same-owner checkpoint cache."""
from __future__ import annotations
import argparse,json,sys,tempfile,inspect
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import SequenceCase,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.core.synapse import GenesisSynapse,_batch_mean
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.research.packed_resource_cache import ResourceCheckpointCache
from ziwago.research.resource_column_archive import pack,unpack,archive_info
from ziwago.app.data import TokenizedDialogPair
import hashlib
@contextmanager
def observe(core,rows,cache_stats):
    native=GenesisSynapse.advance_time;sig=inspect.signature(native);reg=HomeostaticController.regulate;rsig=inspect.signature(reg)
    states={};last_tick={};cache=ResourceCheckpointCache(128*1024);known={id(getattr(c,n)):(i,n) for i,c in enumerate(core.moe_cortex.columns) for n in ("w_ff","w_fb","w_rec")}
    cls=type(core);export=cls.export_runtime_state;load=cls.load_runtime_state;had_export="export_runtime_state" in cls.__dict__;had_load="load_runtime_state" in cls.__dict__
    def owner_key(syn):
        i,n=known[id(syn)];return f"{i}:{n}"
    def sync(syn):
        key=id(syn);state=states.get(key);now=core.chemistry.tick;reason=None
        if state is None:reason="initial"
        else:
            try:equal=torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32))
            except ValueError:equal=False
            if not equal:
                reason="clock_rewind" if now<=last_tick[key] else "topology" if state.mask_sha!=__import__("ziwago.research.resource_column_archive",fromlist=["digest"]).digest(syn.mask) else "unseen_mutation"
        if reason:
            restored=cache.restore(owner_key(syn),syn.u_syn,syn.mask)
            if restored is not None:state=restored;reason="checkpoint_restore"
            else:state=PackedResourceState(syn.u_syn,syn.mask)
            states[key]=state
        last_tick[key]=now
        return state,reason
    @wraps(native)
    def watch(syn,*args,**kw):
        if id(syn) not in known:return native(syn,*args,**kw)
        b=sig.bind(syn,*args,**kw);b.apply_defaults();v=b.arguments;dt=float(v["dt"])
        if dt==0:return native(syn,*args,**kw)
        if v["_legacy_spend_first"]:raise RuntimeError("unexpected legacy resource path in full Flat")
        state,reason=sync(syn)
        pre=_batch_mean(v["s_pre"].detach(),syn.n_pre,name="s_pre") if v["s_pre"] is not None else torch.zeros_like(syn.z_pre)
        pre=pre.clone();spend=bool(syn.externally_clocked) if v["spend_resource"] is None else bool(v["spend_resource"])
        if not spend or v["pre_active"] is False:pre=torch.zeros_like(pre)
        gln=float(getattr(syn,"glutamine_rate",1.));scalar=state.step(pre,dt,gln,syn.mask)
        r=native(syn,*args,**kw)
        if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("full native resource clock mismatch")
        idx,name=known[id(syn)];rows.append(dict(event="clock",column=idx,synapse=name,dt=dt,gln=gln,reset=bool(reason),reason=reason,tick=core.chemistry.tick,raw_positions=syn.u_syn.numel(),packed_positions=scalar,packed_state_bytes=state.storage()))
        return r
    @wraps(reg)
    def control(controller,*args,**kw):
        b=rsig.bind(controller,*args,**kw);b.apply_defaults();v=b.arguments;cols=controller.resolve_columns(v["source"])
        observe_cols=[(i,c) for i,c in enumerate(cols) if id(c.w_ff) in known]
        if not observe_cols:return reg(controller,*args,**kw)
        items=[]
        for i,col in observe_cols:
            for n in ("w_ff","w_fb","w_rec"):
                syn=getattr(col,n);state,reason=sync(syn);items.append((i,n,syn,state,reason))
        result=reg(controller,*args,**kw)
        by={int(r["zone_index"]):r for r in controller.zone_report.values()}
        cfg=controller.cfg;elapsed=float(v["dt_ms"])/float(cfg.regulation_reference_dt_ms)
        for i,n,syn,state,reason in items:
            r=by[i];sigma=float(r["sigma_control"]);mode="depression" if sigma>float(cfg.target_sigma)+float(cfg.sigma_tol) else "potentiation" if sigma<float(cfg.target_sigma)-float(cfg.sigma_tol) else "hold"
            factor=float(cfg.u_syn_depression_factor)**elapsed if mode=="depression" else float(cfg.u_syn_potentiation_rate)*elapsed
            scalar=state.regulate(mode,factor,syn.mask)
            if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("actual full native regulation mismatch")
            rows.append(dict(event="regulate",column=known[id(syn)][0],synapse=n,mode=mode,sigma=sigma,factor=factor,dt=float(v["dt_ms"]),reset=bool(reason),reason=reason,tick=core.chemistry.tick,raw_positions=syn.u_syn.numel()*(mode!="hold"),packed_positions=scalar,packed_state_bytes=state.storage()))
        return result
    @wraps(export)
    def export_watch(self,*args,**kw):
        result=export(self,*args,**kw)
        if self is core:
            for i,c in enumerate(core.moe_cortex.columns):
                for n in ("w_ff","w_fb","w_rec"):
                    syn=getattr(c,n)
                    if id(syn) not in known:raise RuntimeError("native synapse replacement")
                    state,reason=sync(syn);cache.capture(owner_key(syn),state,syn.mask)
                    if reason:rows.append(dict(event="checkpoint_seed",column=i,synapse=n,reset=True,reason=reason,tick=core.chemistry.tick,raw_positions=0,packed_positions=0))
        return result
    @wraps(load)
    def load_watch(self,*args,**kw):
        result=load(self,*args,**kw)
        if self is core:
            for i,c in enumerate(core.moe_cortex.columns):
                for n in ("w_ff","w_fb","w_rec"):
                    syn=getattr(c,n)
                    if id(syn) not in known:raise RuntimeError("native synapse replacement")
                    state=cache.restore(owner_key(syn),syn.u_syn,syn.mask)
                    if state is not None:
                        states[id(syn)]=state;last_tick[id(syn)]=core.chemistry.tick
                        rows.append(dict(event="checkpoint_load",column=i,synapse=n,reset=False,reason="checkpoint_restore",tick=core.chemistry.tick,raw_positions=0,packed_positions=0))
                    else:states.pop(id(syn),None)
        return result
    GenesisSynapse.advance_time=watch;HomeostaticController.regulate=control;cls.export_runtime_state=export_watch;cls.load_runtime_state=load_watch
    try:yield
    finally:
        GenesisSynapse.advance_time=native;HomeostaticController.regulate=reg
        if had_export:cls.export_runtime_state=export
        else:delattr(cls,"export_runtime_state")
        if had_load:cls.load_runtime_state=load
        else:delattr(cls,"load_runtime_state")
        cache_stats.update(dict(hits=cache.hits,misses=cache.misses,evictions=cache.evictions,peak_archive_bytes=cache.peak,entries=len(cache.entries),skipped=cache.skipped))
def cases(core,seed):
    rr={}
    for s,objs in (("train",("pencil","glasses")),("holdout",("folder","clip"))):
        rr[s]=tuple(SequenceCase(f"{seed}:{s}:{o}:{c}",f"{seed}:{s}:{o}:{c}",f"The {o} carries a {c} stripe. Name its color.",f"old_{s}",tuple(core.encode_text(c))+(core.eos_token_id,)) for o in objs for c in ("red","blue"))
    return {"old":(rr["train"],rr["holdout"])}
@torch.no_grad()
def run(path,seed,arm):
    with tempfile.TemporaryDirectory(prefix="lane-packed-checkpoint-cache-") as directory:
        core=construct(path,seed,Path(directory),False);core.life.cfg.homeostasis_interval_ms=4
        try:
            loop=core.spiking_language_loop;inv=cases(core,seed);codec=verify_codec(core,path,inv);initial=core.export_runtime_state();anchor=data_sha256(initial);teacher=[];rows=[];cache={}
            @contextmanager
            def scope():
                if arm=="shadow":
                    with observe(core,rows,cache):yield
                else:yield
            with scope():
                ticks=0;receipts=[]
                for c in inv["old"][0]:
                    a,ra=capture_teacher_positions(core,c);teacher.append(a);ticks+=ra["cost"]["physical_acquisition_ticks"];receipts.append(dict(case=c.case_id,feature_sha256=data_sha256(a.features),targets=a.targets.tolist()))
                loop.w_projector.copy_(compute_projector_proposal(loop,teacher)["candidate"])
                result=score_closed_loop(core,inv["old"][1],max_tokens=3)
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("actual owner rollback")
            return dict(seed=seed,arm=arm,codec=codec,teacher_receipts=receipts,teacher_ticks=ticks,free_ticks=result["physical_ticks"],report=result,rows=rows,cache=cache,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,2989,arm) for arm in ("native","shadow")]
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n")
    v=rr[1]["rows"];x,y=rr
    s=dict(teacher_feature_pairs=sum(a==b for a,b in zip(x["teacher_receipts"],y["teacher_receipts"],strict=True)),raw_free_pairs=sum(a==b for a,b in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),teacher_ticks=sum(r["teacher_ticks"] for r in rr),free_ticks=sum(r["free_ticks"] for r in rr),actual_native_synapse_calls=sum(r["event"]=="clock" for r in v),regulator_resource_calls=sum(r["event"]=="regulate" for r in v),checkpoint_loads=sum(r["event"]=="checkpoint_load" for r in v),reset_reasons={m:sum(r["reason"]==m for r in v) for m in ("initial","clock_rewind","topology","unseen_mutation","checkpoint_restore")},dense_positions=sum(r["raw_positions"] for r in v),packed_positions=sum(r["packed_positions"] for r in v),cache=y["cache"],release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

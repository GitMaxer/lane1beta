#!/usr/bin/env python3
"""V209 actual compact native effective computation into native reusable buffer."""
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
from ziwago.research.packed_effective_buffer import effective_into
from ziwago.core.synapse import GenesisSynapse,_batch_mean
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.research.resource_column_archive import pack,unpack,archive_info
from ziwago.app.data import TokenizedDialogPair
import hashlib
from ziwago.research.packed_resource_cache import ResourceCheckpointCache
@contextmanager
def observe(core,rows,cache_stats):
    native=GenesisSynapse.advance_time;effective=GenesisSynapse._effective_weight;sig=inspect.signature(native);reg=HomeostaticController.regulate;rsig=inspect.signature(reg)
    states={};last_tick={};tokens={};fast_hits=0;slow_checks=0;cache=ResourceCheckpointCache(128*1024);known={id(getattr(c,n)):(i,n) for i,c in enumerate(core.moe_cortex.columns) for n in ("w_ff","w_fb","w_rec")}
    cls=type(core);export=cls.export_runtime_state;load=cls.load_runtime_state;had_export="export_runtime_state" in cls.__dict__;had_load="load_runtime_state" in cls.__dict__
    def owner_key(syn):
        i,n=known[id(syn)];return f"{i}:{n}"
    def token(syn):
        # CPU torch public mutation counter may be unavailable under inference
        # tensors; fall back to complete native comparison.
        try:return (id(syn.u_syn),syn.u_syn._version,id(syn.mask),syn.mask._version)
        except RuntimeError:return None
    def mark(syn):
        tokens[id(syn)]=token(syn)
    def sync(syn):
        nonlocal fast_hits,slow_checks
        key=id(syn);state=states.get(key);now=core.chemistry.tick;reason=None
        t=token(syn)
        if state is not None and t is not None and t==tokens.get(key):
            fast_hits+=1;last_tick[key]=now;return state,None
        slow_checks+=1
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
        last_tick[key]=now;mark(syn)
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
        mark(syn)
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
            mark(syn)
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
                        states[id(syn)]=state;last_tick[id(syn)]=core.chemistry.tick;mark(syn)
                        rows.append(dict(event="checkpoint_load",column=i,synapse=n,reset=False,reason="checkpoint_restore",tick=core.chemistry.tick,raw_positions=0,packed_positions=0))
                    else:states.pop(id(syn),None);tokens.pop(id(syn),None)
        return result
    @wraps(effective)
    def packed_effective(syn,*args,**kw):
        if id(syn) not in known:return effective(syn,*args,**kw)
        # Native buffer contract and actual native consumer are preserved:
        # only form this effective matrix from compact resource state.
        from ziwago.core.synapse import _W_EFF_CACHE
        import time
        a=time.perf_counter_ns();expected=effective(syn,*args,**kw).clone();b=time.perf_counter_ns()
        state,reason=sync(syn);buf=_W_EFF_CACHE[syn];w=effective_into(state,buf,syn.w_slow,syn.w_fast,syn.mask,syn.stp_gain,verify_mask=False);c=time.perf_counter_ns()
        if not torch.equal(expected.view(torch.int32),w.view(torch.int32)):raise RuntimeError("actual full native packed effective mismatch")
        if w.data_ptr()!=buf.data_ptr():raise RuntimeError("native buffer identity changed")
        i,n=known[id(syn)];rows.append(dict(event="effective",column=i,synapse=n,reset=bool(reason),reason=reason,tick=core.chemistry.tick,raw_positions=0,packed_positions=0,native_reference_ns=b-a,packed_sync_compute_ns=c-b,effective_sha256=data_sha256(w)))
        return buf
    GenesisSynapse.advance_time=watch;GenesisSynapse._effective_weight=packed_effective;HomeostaticController.regulate=control;cls.export_runtime_state=export_watch;cls.load_runtime_state=load_watch
    try:yield
    finally:
        GenesisSynapse.advance_time=native;GenesisSynapse._effective_weight=effective;HomeostaticController.regulate=reg
        if had_export:cls.export_runtime_state=export
        else:delattr(cls,"export_runtime_state")
        if had_load:cls.load_runtime_state=load
        else:delattr(cls,"load_runtime_state")
        cache_stats.update(dict(version_fast_hits=fast_hits,full_sync_checks=slow_checks,hits=cache.hits,misses=cache.misses,evictions=cache.evictions,peak_archive_bytes=cache.peak,entries=len(cache.entries),skipped=cache.skipped))

def archive(core,apply):
    rows=[]
    for i,c in enumerate(core.moe_cortex.columns):
        for name in ("w_ff","w_fb","w_rec"):
            s=getattr(c,name);blob=pack(s.u_syn,s.mask,modal=True);sha=hashlib.sha256(blob).hexdigest()
            if apply:
                v=unpack(blob,s.mask,sha)
                if not torch.equal(v.view(torch.int32),s.u_syn.view(torch.int32)):raise RuntimeError("native resource archive mismatch")
                s.u_syn.copy_(v)
            rows.append(dict(column=i,synapse=name,resource_sha256=data_sha256(s.u_syn),mask_sha256=data_sha256(s.mask),weight_sha256=data_sha256((s.w_slow,s.w_fast)),sha256=sha,**archive_info(blob)))
    return rows
@torch.no_grad()
def run(path,seed,arm,interval):
    with tempfile.TemporaryDirectory(prefix="lane-trained-resource-") as directory:
        core=construct(path,seed,Path(directory),False);core.life.cfg.homeostasis_interval_ms=interval
        try:
            loop=core.spiking_language_loop;initial=core.export_runtime_state();anchor=data_sha256(initial);rows=[];clock_rows=[];cache={}
            core.episodic_token_evidence_enabled=True
            with (observe(core,clock_rows,cache) if arm=="archive" else __import__("contextlib").nullcontext()):
                # Explicit actual owner snapshot is captured inside continuous observer.
                initial=core.export_runtime_state();anchor=data_sha256(initial)
                for wave,facts in enumerate(((("comb","red"),("jug","blue"),("tray","green"),("hook","white")),(("badge","red"),("towel","blue"),("glove","green"),("ruler","white"))),1):
                    core.life.cfg.criticality_target=.55 if wave==1 else 1.25
                    pairs=[TokenizedDialogPair("native-resource-checkpoint",core.encode_text(f"A {v} sticker marks the {o}. What color?"),core.encode_text(v)) for o,v in facts]
                    start=core.chemistry.tick
                    stats=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"])
                    ticks=core.chemistry.tick-start;before=data_sha256(core.export_runtime_state());detail=archive(core,arm=="archive")
                    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("resource checkpoint altered native state")
                    rows.append(dict(wave=wave,controller_target=core.life.homeostatic.cfg.target_sigma,actual_ticks=ticks,module_updates=stats["module_updates"],spiking_updates=stats["spiking_token_updates"],state_sha256=before,projector_sha256=data_sha256(loop.w_projector),details=detail))
                cases=tuple(SequenceCase(f"{seed}:{o}:{v}",f"{seed}:{o}:{v}",f"The {o} wears a {v} sticker. Name its color.","old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)) for o,v in (("pocket","red"),("shelf","blue"),("mug","green"),("brush","white")))
                before=data_sha256(core.export_runtime_state());result=score_closed_loop(core,cases,max_tokens=3)
                if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual free rollback")
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final full owner rollback")
            return dict(seed=seed,arm=arm,interval=interval,waves=rows,clock_rows=clock_rows,cache=cache,report=result,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,3571,arm,4) for arm in ("native","archive")]
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n")
    details=[x for r in rr if r["arm"]=="archive" for w in r["waves"] for x in w["details"]]
    s=dict(actual_native_regulator_resource_calls=sum(x["event"]=="regulate" for r in rr for x in r["clock_rows"]),regulator_modes={m:sum(x["event"]=="regulate" and x["mode"]==m for r in rr for x in r["clock_rows"]) for m in ("depression","potentiation","hold")},reset_reasons={m:sum(x["reason"]==m for r in rr for x in r["clock_rows"]) for m in ("initial","clock_rewind","topology","unseen_mutation","checkpoint_restore")},actual_packed_effective_calls=sum(x["event"]=="effective" for r in rr for x in r["clock_rows"]),native_reference_effective_ns=sum(x.get("native_reference_ns",0) for r in rr for x in r["clock_rows"]),packed_sync_compute_ns=sum(x.get("packed_sync_compute_ns",0) for r in rr for x in r["clock_rows"]),actual_native_clock_calls_observed=sum(x["event"]=="clock" for r in rr for x in r["clock_rows"]),checkpoint_loads=sum(x["event"]=="checkpoint_load" for r in rr for x in r["clock_rows"]),cache=rr[1]["cache"],dense_positions=sum(x["raw_positions"] for r in rr for x in r["clock_rows"]),packed_positions=sum(x["packed_positions"] for r in rr for x in r["clock_rows"]),resource_resets=sum(x["reset"] for r in rr for x in r["clock_rows"]),actual_training_ticks=sum(w["actual_ticks"] for r in rr for w in r["waves"]),actual_spiking_updates=sum(w["spiking_updates"] for r in rr for w in r["waves"]),actual_free_ticks=sum(r["report"]["physical_ticks"] for r in rr),matched_waves=sum(x==y for a,b in zip(rr[::2],rr[1::2],strict=True) for x,y in zip(a["waves"],b["waves"],strict=True)),resource_weight_details_equal=sum(x["details"]==y["details"] for a,b in zip(rr[::2],rr[1::2],strict=True) for x,y in zip(a["waves"],b["waves"],strict=True)),projector_equal=sum(x["projector_sha256"]==y["projector_sha256"] for a,b in zip(rr[::2],rr[1::2],strict=True) for x,y in zip(a["waves"],b["waves"],strict=True)),full_raw_free_equal=sum(x==y for a,b in zip(rr[::2],rr[1::2],strict=True) for x,y in zip(a["report"]["rows"],b["report"]["rows"],strict=True)),raw_resource_bytes=sum(x["raw_bytes"] for x in details),archive_bytes=sum(x["archive_bytes"] for x in details),exceptions=sum(x["exceptions"] for x in details),dense_fallbacks=sum(x["mode"]=="dense" for x in details),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

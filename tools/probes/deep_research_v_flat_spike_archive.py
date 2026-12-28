#!/usr/bin/env python3
"""V189 actual Flat cortex-to-mesh binary event roundtrip and contiguous archive."""
from __future__ import annotations
import argparse,hashlib,inspect,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_full_resource_homeostasis_stress import archive
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.spike_block_archive import encode,SpikeBlockArchive
from tools.probes.binary_event_codec import encode as legacy_encode,decode as legacy_decode
@contextmanager
def observe(core,arm,rows,segments):
    cortex=core.moe_cortex;mesh=cortex.synaptic_mesh;mc=type(mesh);cc=type(cortex);orig=mc.integrate;step=cc.step;sig=inspect.signature(orig)
    pending=[];current=[]
    def finish():
        if not current:return
        t=current[0][0];e=np.stack([r[1] for r in current]);o=np.stack([r[2] for r in current])
        anchor=bytes.fromhex(data_sha256((t,e.tobytes(),o.tobytes(),tuple(r[3] for r in current))))
        legacy=legacy_encode(e,o,source_anchor=anchor,start_tick=t);le,lo,_=legacy_decode(legacy,source_anchor=anchor,start_tick=t)
        if not (np.array_equal(le,e) and np.array_equal(lo,o)):raise RuntimeError("legacy archive mismatch")
        b=encode(e,o,source_anchor=anchor,start_tick=t,chunk=16);a=SpikeBlockArchive(b,source_anchor=anchor,packet_sha256=hashlib.sha256(b).hexdigest());de,do,_=a.read()
        if not(np.array_equal(de,e) and np.array_equal(do,o)):raise RuntimeError("contiguous actual frame archive mismatch")
        segments.append(dict(start=t,end=t+len(e)-1,ticks=len(e),spikes=int(e.sum()),observed_zone_ticks=int(o.sum()),raw_float_bytes=e.nbytes*4,raw_bool_bytes=e.nbytes,legacy_bytes=len(legacy),block_bytes=len(b),anchor=anchor.hex(),raster_sha256=hashlib.sha256(e.tobytes()+o.tobytes()).hexdigest()))
        current.clear()
    @wraps(orig)
    def watch(self,*args,**kwargs):
        if self is not mesh:return orig(self,*args,**kwargs)
        b=sig.bind(self,*args,**kwargs);b.apply_defaults()
        x=b.arguments["spikes_by_zone"];w=b.arguments["zone_weights"];t=b.arguments["tick_id"]
        if x.device.type!="cpu" or not torch.is_floating_point(x) or not bool(((x==0)|(x==1)).all()):raise RuntimeError("actual mesh raster is not CPU binary")
        e=x.detach().bool().numpy().copy();o=(w>0).detach().numpy().copy()
        if e[~o].any():raise RuntimeError("unobserved zone emits")
        anchor=bytes.fromhex(data_sha256((t,x,w)));blob=encode(e[None],o[None],source_anchor=anchor,start_tick=t,chunk=1)
        if arm=="roundtrip":
            a=SpikeBlockArchive(blob,source_anchor=anchor,packet_sha256=hashlib.sha256(blob).hexdigest());de,do,_=a.read();y=torch.from_numpy(de[0]).to(dtype=x.dtype)
            if not torch.equal(y.view(torch.int32),x.view(torch.int32)) or not np.array_equal(do[0],o):raise RuntimeError("physical mesh input not bit equal")
            b.arguments["spikes_by_zone"]=y
        result=orig(*b.args,**b.kwargs)
        pending.append((t,e,o,data_sha256((result.activity,result.winner_zone,result.final_source,result.zonal_eligibility,result.recurrent_eligibility))))
        return result
    @wraps(step)
    def seen(self,*args,**kwargs):
        if self is not cortex:return step(self,*args,**kwargs)
        r=step(self,*args,**kwargs)
        for frame in r.zone_event_frames:
            if not pending:raise RuntimeError("missing actual mesh receipt")
            t,e,o,h=pending.pop(0)
            obs=np.zeros(len(o),bool);obs[list(frame.active_zone_ids)]=True
            if t!=frame.tick_id or not np.array_equal(o,obs) or not np.array_equal(e,frame.spikes_by_zone.bool().numpy()):raise RuntimeError("actual source observation mismatch")
            if current and t!=current[-1][0]+1:finish()
            current.append((t,e,o,h));rows.append(dict(tick=t,spikes=int(e.sum()),active=list(frame.active_zone_ids),input_sha256=data_sha256(frame.spikes_by_zone),mesh_sha256=h,mesh_activity_sha256=data_sha256(frame.mesh_activity),final_source_sha256=data_sha256(frame.mesh_final_source)))
        return r
    mc.integrate=watch;cc.step=seen
    try:yield
    finally:
        try:
            if pending:raise RuntimeError("unmatched actual mesh event")
            finish()
        finally:mc.integrate=orig;cc.step=step
@torch.no_grad()
def run(path,seed,arm):
    with tempfile.TemporaryDirectory(prefix="lane-flat-raster-") as directory:
        core=construct(path,seed,Path(directory),False);core.life.cfg.homeostasis_interval_ms=4
        try:
            initial=core.export_runtime_state();anchor=data_sha256(initial);core.episodic_token_evidence_enabled=True
            rows=[];segments=[];waves=[]
            with observe(core,arm,rows,segments):
                for wave,facts in enumerate(((("comb","red"),("jug","blue"),("tray","green"),("hook","white")),(("badge","red"),("towel","blue"),("glove","green"),("ruler","white"))),1):
                    pairs=[TokenizedDialogPair("native-raster-archive",core.encode_text(f"A {v} sticker marks the {o}. What color?"),core.encode_text(v)) for o,v in facts]
                    start=core.chemistry.tick
                    s=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"])
                    waves.append(dict(wave=wave,ticks=core.chemistry.tick-start,updates=s["spiking_token_updates"],details=archive(core,False),projector_sha256=data_sha256(core.spiking_language_loop.w_projector)))
                cases=tuple(SequenceCase(f"{seed}:{o}:{v}",f"{seed}:{o}:{v}",f"The {o} wears a {v} sticker. Name its color.","old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)) for o,v in (("pocket","red"),("shelf","blue"),("mug","green"),("brush","white")))
                result=score_closed_loop(core,cases,max_tokens=3)
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("native owner rollback mismatch")
            return dict(seed=seed,arm=arm,rows=rows,segments=segments,waves=waves,report=result)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,3413,arm) for arm in ("native","roundtrip")];x,y=rr
    s=dict(physical_mesh_calls=len(y["rows"]),exact_mesh_rows=sum(a==b for a,b in zip(x["rows"],y["rows"],strict=True)),actual_spikes=sum(v["spikes"] for v in y["rows"]),wave_pairs=sum(a==b for a,b in zip(x["waves"],y["waves"],strict=True)),raw_free_pairs=sum(a==b for a,b in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),training_ticks=sum(w["ticks"] for r in rr for w in r["waves"]),free_ticks=sum(r["report"]["physical_ticks"] for r in rr),segments=len(y["segments"]),bytes={k:sum(r[k] for r in y["segments"]) for k in ("raw_float_bytes","raw_bool_bytes","legacy_bytes","block_bytes")},release_permitted=False)
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

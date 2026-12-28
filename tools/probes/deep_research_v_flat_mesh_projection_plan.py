#!/usr/bin/env python3
"""V244 actual full Flat version-bound sparse native mesh plan"""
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
from ziwago.research.mesh_batch1_projection_plan import MeshProjectionPlan
from ziwago.cortex import moe_cortex as mc
@contextmanager
def observe(core,arm,rows,segments):
    import time
    original=mc._project_zonal_events;plans={}
    @wraps(original)
    def watch(spikes,targets,weights,k,**kw):
        t=time.perf_counter_ns();expected=original(spikes,targets,weights,k,**kw);native_ns=time.perf_counter_ns()-t
        if arm=="roundtrip":
            t=time.perf_counter_ns();key=(id(targets),id(weights));plan=plans.get(key);hit=plan is not None and plan.current(targets,weights)
            if not hit:
                try:plan=MeshProjectionPlan(targets,weights,k);plans[key]=plan
                except ValueError:plan=None
            out,used=plan.project(spikes,targets,weights,k,original) if plan is not None else (original(spikes,targets,weights,k),False)
            candidate_ns=time.perf_counter_ns()-t
            if not torch.equal(out.view(torch.int32),expected.view(torch.int32)):raise RuntimeError("actual sparse mesh projection mismatch")
        else:out=expected;used=False;candidate_ns=0;hit=False
        rows.append(dict(input_sha256=data_sha256(spikes),out_sha256=data_sha256(out),spikes=int(spikes.count_nonzero()),positions=spikes.numel(),admitted=used,hit=hit,native_ns=native_ns,candidate_ns=candidate_ns))
        return out
    mc._project_zonal_events=watch
    try:yield
    finally:mc._project_zonal_events=original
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
    rr=[run(a.assets,3967,arm) for arm in ("native","roundtrip")];x,y=rr
    s=dict(physical_mesh_calls=len(y["rows"]),exact_mesh_rows=sum(all(a[k]==b[k] for k in ("input_sha256","out_sha256","spikes","positions")) for a,b in zip(x["rows"],y["rows"],strict=True)),actual_spikes=sum(v["spikes"] for v in y["rows"]),admitted=sum(r["admitted"] for r in y["rows"]),version_hits=sum(r["hit"] for r in y["rows"]),native_reference_ns=sum(r["native_ns"] for r in y["rows"]),candidate_ns=sum(r["candidate_ns"] for r in y["rows"]),wave_pairs=sum(a==b for a,b in zip(x["waves"],y["waves"],strict=True)),raw_free_pairs=sum(a==b for a,b in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),training_ticks=sum(w["ticks"] for r in rr for w in r["waves"]),free_ticks=sum(r["report"]["physical_ticks"] for r in rr),release_permitted=False)
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

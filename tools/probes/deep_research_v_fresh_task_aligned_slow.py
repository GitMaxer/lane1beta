#!/usr/bin/env python3
"""Independent fresh official speaker-disjoint reserve for source-frozen task memory feedback."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions as vision_exclusions
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions as acoustic_exclusions
from tools.probes.deep_research_v_task_aligned_slow_current import extract,run
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);m=(aud if a.acoustic else vis).manifest(a.assets);seed=4511 if a.acoustic else 4513;g=torch.Generator().manual_seed(seed);dim=(aud if a.acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));rng=np.random.default_rng(seed);inv=[];ticks=0
    if a.acoustic:
        import h5py
        ex,prior=acoustic_exclusions(ROOT/"reports/research",m)
        with h5py.File(a.assets/"shd_train.h5","r") as tr,h5py.File(a.assets/"shd_test.h5","r") as te:
            speakers=set(map(int,tr["extra/speaker"][:]))
            for split,f,quota in (("train",tr,4),("test",te,2)):
                for label in range(20):
                    selected=0;labels=f["labels"][:];ss=f["extra/speaker"][:]
                    ix=[int(i) for i in np.flatnonzero(labels==label) if int(i) not in ex[split] and (split=="train" or int(ss[i]) not in speakers)]
                    for i in rng.permutation(ix):
                        i=int(i);x,total,cropped=aud.event_bins(f["spikes/times"][i],f["spikes/units"][i])
                        if cropped:continue
                        _,r=extract(x,seed,w,"native",0.);ticks+=r["ticks"]
                        inv.append(dict(index=i,split=split,label=label,speaker=int(ss[i]),input_sha256=data_sha256(x),events=total,native_raster_sha256=r["raster"]));selected+=1
                        if selected==quota:break
                    if selected!=quota:raise RuntimeError("insufficient balanced unobserved speaker reserve")
    else:
        ex,hashes,prior=vision_exclusions(ROOT/"reports/research",m)
        for split,quota in (("Train",6),("Test",4)):
            with zipfile.ZipFile(a.assets/(split+".zip")) as f:
                names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
                for label in range(10):
                    selected=0
                    for idx in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                        idx=str(idx);raw=f.read(idx);h=hashlib.sha256(raw).hexdigest();x,rc=vis.event_bins(raw)
                        if h in hashes or rc["cropped"]:continue
                        hashes.add(h);_,r=extract(x,seed,w,"native",0.);ticks+=r["ticks"]
                        inv.append(dict(index=idx,split=split,label=label,sha256=h,events=rc["events"],native_raster_sha256=r["raster"]));selected+=1
                        if selected==quota:break
                    if selected!=quota:raise RuntimeError("insufficient balanced unobserved source")
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,inventory=inv,prior_files=prior,independent_recordings=True,baseline_acquisition_ticks=ticks,release_permitted=False),indent=2,allow_nan=False)+"\n")
    src="shd_task_aligned_slow_current_v404" if a.acoustic else "task_aligned_slow_current_v403";policy=json.loads((ROOT/"reports/research"/src/"summary.json").read_text())["runs"][0]["frozen"]
    out=run(a.assets,{"inventory":inv},seed,a.acoustic,policy)
    (d/"raw.json").write_text(json.dumps(dict(asset_hashes=m,inventory=inv,baseline_acquisition_ticks=ticks,run=out,release_permitted=False),indent=2,allow_nan=False)+"\n")
    for record in out["records"]:record.pop("rows")
    (d/"summary.json").write_text(json.dumps(dict(seed=seed,baseline_acquisition_ticks=ticks,source_frozen_policy=policy,run=out,release_permitted=False),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()

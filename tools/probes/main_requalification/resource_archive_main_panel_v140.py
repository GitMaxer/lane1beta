#!/usr/bin/env python3
"""V140 exact current-main resource archive inside independent real Flat distribution paths."""
from __future__ import annotations
import argparse,json,sys,tempfile,hashlib
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research.public_bpe_helpers import check_assets,construct,verify_codec
from tools.probes.deep_research.native_continual import SequenceCase,compute_projector_proposal,score_closed_loop
from tools.probes.deep_research.subspace_main_panel_v68 import capture_actual
from tools.probes.deep_research.resource_column_archive import pack,unpack,archive_info
from ziwago.organism.trainer_handoff import data_sha256
@contextmanager
def archive_native_resources(core,out,seed,phase,rows):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(*args,**kw):
        r=native(*args,**kw);details=[]
        for i,col in enumerate(core.moe_cortex.columns):
            for synname in ("w_ff","w_fb","w_rec"):
                syn=getattr(col,synname);orig=syn.u_syn;wsha=data_sha256(syn.w_slow);blob=pack(orig,syn.mask);sha=hashlib.sha256(blob).hexdigest();restored=unpack(blob,syn.mask,sha)
                if not torch.equal(orig.view(torch.int32),restored.view(torch.int32)):raise RuntimeError("native resource archive mismatch")
                orig.copy_(restored)
                if data_sha256(syn.w_slow)!=wsha:raise RuntimeError("native weight changed")
                if not rows and i==0 and synname=="w_ff":(out/f"{seed}_{phase}_example.bin").write_bytes(blob)
                details.append(dict(column=i,synapse=synname,shape=list(orig.shape),sha256=sha,**archive_info(blob)))
        rows.append(dict(phase=phase,position=len(args[1]) if len(args)>1 else None,tick=core.chemistry.tick,details=details))
        return r
    setattr(core,name,watch)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)
def cases(core,seed):
    rr={}
    for s,objs in (("train",("pouch","stool")),("holdout",("cart","screen"))):
        rr[s]=tuple(SequenceCase(f"{seed}:{s}:{o}:{c}",f"{seed}:{s}:{o}:{c}",f"A {c} stripe is on the {o}. What color is the stripe?",f"old_{s}",tuple(core.encode_text(c))+(core.eos_token_id,)) for o in objs for c in ("red","blue"))
    return {"old":(rr["train"],rr["holdout"])}
@torch.no_grad()
def run(path,seed,out):
    with tempfile.TemporaryDirectory(prefix="lane-resource-archive-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;inv=cases(core,seed);codec=verify_codec(core,path,inv);initial=loop.w_projector.clone();teacher=[];trrows=[];free_rows=[];teacher_physical=0
            for c in inv["old"][0]:
                a,ra=capture_actual(core,c)
                with archive_native_resources(core,out,seed,"teacher",trrows):b,rb=capture_actual(core,c)
                if not torch.equal(a.features,b.features) or not torch.equal(a.targets,b.targets):raise RuntimeError("archived teacher path mismatch")
                teacher.append(a);teacher_physical+=ra+rb
            loop.w_projector.copy_(compute_projector_proposal(loop,teacher)["candidate"])
            before=data_sha256(core.export_runtime_state());baseline=score_closed_loop(core,inv["old"][1],max_tokens=3)
            with archive_native_resources(core,out,seed,"free",free_rows):archived=score_closed_loop(core,inv["old"][1],max_tokens=3)
            if baseline!=archived or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("full actual free receipt mismatch")
            loop.w_projector.copy_(initial)
            return dict(seed=seed,codec=codec,teacher_rows=trrows,free_rows=free_rows,teacher_feature_pairs=len(teacher),teacher_ticks=teacher_physical,free_ticks=baseline["physical_ticks"]+archived["physical_ticks"],raw_free_pairs=len(baseline["rows"]),raw_free_equal=True,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in (2647,):
        r=run(a.assets,seed,d);runs.append(r);print(seed,r["teacher_ticks"],r["free_ticks"],flush=True)
        (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    details=[x for r in runs for k in ("teacher_rows","free_rows") for rr in r[k] for x in rr["details"]]
    s=dict(teacher_feature_pairs=sum(r["teacher_feature_pairs"] for r in runs),raw_free_pairs=sum(r["raw_free_pairs"] for r in runs),teacher_ticks=sum(r["teacher_ticks"] for r in runs),free_ticks=sum(r["free_ticks"] for r in runs),resource_archive_observations=len(details),raw_resource_bytes=sum(x["raw_bytes"] for x in details),archive_bytes=sum(x["archive_bytes"] for x in details),dense_fallbacks=sum(x["mode"]=="dense" for x in details),exceptions=sum(x["exceptions"] for x in details),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

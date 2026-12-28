#!/usr/bin/env python3
"""Actual native context teacher ridge full-vocabulary strict-winner certificate."""
from __future__ import annotations
import argparse,json,sys,tempfile,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.projector_rank_certificate import RankCertificate
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,f):
    seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-rank-cert-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;facts=list(zip(objects,VALUES));pairs=[];cases=[]
            for j,(o,v) in enumerate(facts):
                p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                pairs.append(TokenizedDialogPair("native-context-address",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            start=core.chemistry.tick;core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-start
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);w0=loop.w_projector.detach().clone();caps=[];rec=[]
            for c in cases:
                x,r=capture_teacher_positions(core,c);caps.append(x);rec.append(r)
            xx=torch.cat([v.features for v in caps]);yy=torch.cat([v.targets for v in caps]);w=fit_weighted(xx,yy,vocab,ridge=.01)
            loop.w_projector.copy_(w);q=[];native_rows=[];ticks=0
            for j,(o,v) in enumerate(facts[:4]):
                for k,p in (("exact",source(context,o)),("para",paraphrase(context,o)),("unknown",source("airport",o))):
                    case=SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,))
                    with observe_features(core) as observed:r=score_closed_loop(core,(case,),max_tokens=3)
                    ticks+=r["physical_ticks"]
                    for z in observed:
                        if z["eventful"]:q.append(z["feature"].clone());native_rows.append(z["winner"])
            loop.w_projector.copy_(w0)
            x=torch.stack(q);t=time.perf_counter_ns();cert=RankCertificate(w,data_sha256(w));compile_ns=time.perf_counter_ns()-t
            a,ex,err=cert.certify(x);prob=cert.probability_bounds(a,ex,err);exact=ex.index_select(1,cert.index);bound=err.index_select(1,cert.index)
            rows=[]
            for layout,ww in (("contiguous",w.contiguous()),("transposed",w.T.contiguous().T)):
                native_batch=x@ww;native_single=torch.stack([r@ww for r in x])
                for kind,native in (("batch",native_batch),("single",native_single)):
                    delta=(native.double()-exact).abs()
                    if not bool((delta<=bound).all()):raise RuntimeError("actual FP32 interval failed")
                    for i,r in enumerate(a):
                        winner=int(native[i].argmax())
                        if r["certified"] and winner!=r["winner"]:raise RuntimeError("actual rank certificate failure")
                        p=float(torch.softmax(native[i].double(),dim=0)[winner]);interval=prob[i]
                        if interval is not None and not interval[0]<=p<=interval[1]:raise RuntimeError("actual probability interval failed")
                        rows.append(dict(layout=layout,kind=kind,row=i,certified=r["certified"],certified_winner=r["winner"],native_winner=winner,max_error=float(delta[i].max()),max_bound=r["max_bound"],margin=r["margin"],native_probability=p,probability_interval=interval))
            if [vocab[int(r.argmax())] for r in torch.stack([row@w for row in x])]!=native_rows:raise RuntimeError("native observed winner mismatch")
            # Deliberate same-column tie control with actual learned column and
            # actual observed query, no behavioral/native W edit.
            first=int((x[0]@w).argmax());other=(first+1)%w.shape[1];tie=w.clone();tie[:,other]=tie[:,first]
            tc=RankCertificate(tie,data_sha256(tie));tie_res,_,_=tc.certify(x[0])
            if tie_res[0]["certified"]:raise RuntimeError("near-tie control falsely certified")
            timing={"dense":[],"rank":[]}
            for repeat in range(7):
                for name in (("dense","rank") if repeat%2 else ("rank","dense")):
                    start=time.perf_counter_ns()
                    for _ in range(8):
                        if name=="dense":(x@w).argmax(1)
                        else:cert.certify(x)
                    if repeat:timing[name].append((time.perf_counter_ns()-start)/8)
            return dict(seed=seed,vocab=len(vocab),width=w.shape[0],unique=cert.unique.shape[1],training_ticks=train_ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),actual_free_ticks=ticks,actual_features=len(x),compile_ns=compile_ns,rows=rows,tie_refused=True,median_batch_ns={k:statistics.median(v) for k,v in timing.items()},release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k!="rows"};s.update(comparisons=len(r["rows"]),certified=sum(v["certified"] for v in r["rows"]),max_error=max(v["max_error"] for v in r["rows"]),max_bound=max(v["max_bound"] for v in r["rows"]),max_probability_interval=max(v["probability_interval"][1]-v["probability_interval"][0] for v in r["rows"] if v["probability_interval"] is not None));(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

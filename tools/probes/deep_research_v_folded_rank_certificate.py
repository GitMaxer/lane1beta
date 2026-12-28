#!/usr/bin/env python3
"""Actual native weighted folded teacher certificate without dense compilation."""
from __future__ import annotations
import argparse,json,sys,tempfile,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,score_closed_loop,feature_coordinates
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.projector_rank_certificate import RankCertificate
from ziwago.research.folded_rank_certificate import FoldedRankCertificate,digest
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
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
            xx=torch.cat([v.features for v in caps]);yy=torch.cat([v.targets for v in caps]);ledger=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01)
            rows=[]
            for cap in caps:
                if len(cap.features):
                    weights=torch.where(cap.targets==core.eos_token_id,.25,1.).double();rows.append((cap,weights,receipt(cap,weights)))
            folded=ledger.revise(add=tuple(rows),expected_sha256=ledger.sha256())
            t=time.perf_counter_ns();direct=FoldedRankCertificate(folded,digest(folded));direct_ns=time.perf_counter_ns()-t
            w=folded.materialize()
            ref=fit_weighted(xx,yy,vocab,ridge=.01,weights=torch.cat([z[1] for z in rows]))
            if not torch.equal(w,ref):raise RuntimeError("actual weighted folded full W mismatch")
            del ref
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
            a,ex,err=cert.certify(x);exact=ex.index_select(1,cert.index);bound=err.index_select(1,cert.index)
            b,z,e=direct.certify(x);probs=direct.probability_bounds(b,z,e)
            if [(r["certified"],r["winner"]) for r in a]!=[(r["certified"],r["winner"]) for r in b]:raise RuntimeError("folded/full certificate decision mismatch")
            if not direct.current(folded):raise RuntimeError("folded teacher source changed")
            rows=[]
            for layout,ww in (("contiguous",w.contiguous()),("transposed",w.T.contiguous().T)):
                native_batch=x@ww;native_single=torch.stack([r@ww for r in x])
                for kind,native in (("batch",native_batch),("single",native_single)):
                    delta=(native.double()-exact).abs()
                    if not bool((delta<=bound).all()):raise RuntimeError("actual FP32 interval failed")
                    for i,r in enumerate(a):
                        winner=int(native[i].argmax())
                        if r["certified"] and winner!=r["winner"]:raise RuntimeError("actual rank certificate failure")
                        if probs[i] is not None:
                            p=float(native[i].double().softmax(0)[winner])
                            if not probs[i][0]<=p<=probs[i][1]:raise RuntimeError("actual direct full vocabulary probability bound failed")
                        rows.append(dict(layout=layout,kind=kind,row=i,certified=r["certified"],certified_winner=r["winner"],native_winner=winner,max_error=float(delta[i].max()),max_bound=r["max_bound"],margin=r["margin"]))
            if [vocab[int(r.argmax())] for r in torch.stack([row@w for row in x])]!=native_rows:raise RuntimeError("native observed winner mismatch")
            # Deliberate same-column tie control with actual learned column and
            # actual observed query, no behavioral/native W edit.
            from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
            first=int((x[0]@w).argmax());support=folded.support.tolist();values=folded.values.clone();common=folded.common
            if first in support:
                other=next(j for j in range(len(vocab)) if j not in set(support));new=sorted(support+[other])
                vv=torch.stack([w[:,first] if j==other else w[:,j] for j in new],1)
                tie=FoldedWeightedProjector(vocab,torch.tensor(new),vv,common,"actual-tie-control")
                tc=FoldedRankCertificate(tie,digest(tie));tie_res,_,_=tc.certify(x[0])
                if tie_res[0]["certified"]:raise RuntimeError("actual folded tie falsely certified")
            timing={"dense":[],"rank":[],"folded":[]}
            for repeat in range(7):
                for name in (("dense","rank","folded") if repeat%2 else ("folded","rank","dense")):
                    start=time.perf_counter_ns()
                    for _ in range(8):
                        if name=="dense":(x@w).argmax(1)
                        elif name=="rank":cert.certify(x)
                        else:direct.certify(x)
                    if repeat:timing[name].append((time.perf_counter_ns()-start)/8)
            return dict(seed=seed,vocab=len(vocab),width=w.shape[0],unique=cert.unique.shape[1],training_ticks=train_ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),actual_free_ticks=ticks,actual_features=len(x),compile_ns=compile_ns,direct_compile_ns=direct_ns,direct_tensor_bytes=direct.tensor_bytes(),full_certificate_tensor_bytes=sum(t.numel()*t.element_size() for t in (cert.unique,cert.abs,cert.index,cert.counts,cert.first)),folded_weight_bytes=folded.tensor_bytes(),dense_weight_bytes=w.numel()*w.element_size(),direct_probability_width=max((v[1]-v[0] for v in probs if v is not None),default=None),rows=rows,tie_refused=True,median_batch_ns={k:statistics.median(v) for k,v in timing.items()},release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k!="rows"};s.update(comparisons=len(r["rows"]),certified=sum(v["certified"] for v in r["rows"]),max_error=max(v["max_error"] for v in r["rows"]),max_bound=max(v["max_bound"] for v in r["rows"]));(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

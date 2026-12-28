#!/usr/bin/env python3
"""Actual native staged context teacher acquisition, folded exact row ledger."""
from __future__ import annotations
import argparse,json,sys,tempfile,hashlib,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,score_closed_loop,feature_coordinates
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
from ziwago.app.data import TokenizedDialogPair
@torch.no_grad()
def run(path,f):
    seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-context-ledger-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;facts=list(zip(objects,VALUES));inventory=[];stages=[];all_caps=[];ledger=None
            for wave,subset in enumerate((facts[:4],facts[4:]),1):
                pairs=[];cases=[]
                for j,(o,v) in enumerate(subset):
                    p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                    pairs.append(TokenizedDialogPair("native-context-address",q,y));cases.append(SequenceCase(f"{seed}:wave{wave}:{j}",f"{seed}:wave{wave}:{j}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,)))
                start=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-start
                core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);stock=loop.w_projector.detach().clone();caps=[];rec=[]
                for c in cases:
                    a,r=capture_teacher_positions(core,c);rec.append(r)
                    if len(a.features):
                        w=torch.where(a.targets==core.eos_token_id,.25,1.).double();caps.append((a,w,receipt(a,w)))
                if not caps:raise RuntimeError("no eventful teaching for wave")
                if ledger is None:ledger=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01)
                if tuple(vocab)!=ledger.vocab:raise RuntimeError("native full vocabulary drift")
                all_caps.extend(caps);folded=ledger.revise(add=tuple(caps),expected_sha256=ledger.sha256())
                t=time.perf_counter_ns();blob=pack(ledger);mid=time.perf_counter_ns();sha=hashlib.sha256(blob).hexdigest();restored=restore(blob,vocab,feature_coordinates(loop),sha);end=time.perf_counter_ns()
                if restored.sha256()!=ledger.sha256() or not torch.equal(restored.solve().materialize(),folded.materialize()):raise RuntimeError("actual teacher archive restore mismatch")
                try:restore(blob,vocab,"00"*32,sha)
                except ValueError:pass
                else:raise RuntimeError("wrong teacher owner archive accepted")
                ledger=restored
                x=torch.cat([c.features for c,w,r in all_caps]);y=torch.cat([c.targets for c,w,r in all_caps]);ww=torch.cat([w for c,w,r in all_caps])
                dense=folded.materialize();ref=fit_weighted(x,y,vocab,weights=ww,ridge=.01);err=float((dense-ref).abs().max())
                if err>1e-6:raise RuntimeError("folded native teacher mismatch")
                tests=tuple(SequenceCase(f"{seed}:{j}:para",f"{seed}:{j}:para",paraphrase(context,o),"old_holdout" if j<4 else "new_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)) for j,(o,v) in enumerate(facts))
                loop.w_projector.copy_(dense);report=score_closed_loop(core,tests,max_tokens=3)
                loop.w_projector.copy_(stock)
                stages.append(dict(wave=wave,archive_bytes=len(blob),archive_sha256=sha,pack_ns=mid-t,restore_ns=end-mid,native_training_ticks=ticks,native_updates=stat["spiking_token_updates"],teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),folded_bytes=folded.tensor_bytes(),dense_bytes=dense.numel()*dense.element_size(),weight_delta=err,ledger=ledger.report(),teacher_receipts=rec,raw=report))
            # Retract explicit observed old source. Compare clean authenticated
            # rebuild, then actual native free evaluation; deletion is not retention.
            removed=all_caps[0];before=ledger.sha256()
            try:ledger.revise(retract=((removed[0].case_id,"0"*64),),expected_sha256=before)
            except ValueError:pass
            else:raise RuntimeError("wrong teacher retraction accepted")
            if ledger.sha256()!=before:raise RuntimeError("non-atomic wrong retraction")
            folded=ledger.revise(retract=((removed[0].case_id,removed[2]),),expected_sha256=ledger.sha256());clean=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01);rebuild=clean.revise(add=tuple(all_caps[1:]),expected_sha256=clean.sha256())
            t=time.perf_counter_ns();blob=pack(ledger);mid=time.perf_counter_ns();sha=hashlib.sha256(blob).hexdigest();r=restore(blob,vocab,feature_coordinates(loop),sha);end=time.perf_counter_ns()
            if r.sha256()!=ledger.sha256() or not torch.equal(r.solve().materialize(),folded.materialize()):raise RuntimeError("actual retracted teacher archive restore mismatch")
            ledger=r
            dense=folded.materialize();err=float((dense-rebuild.materialize()).abs().max())
            if err:raise RuntimeError("clean original row rebuild mismatch")
            loop.w_projector.copy_(dense);report=score_closed_loop(core,tests,max_tokens=3);loop.w_projector.copy_(stock)
            stages.append(dict(wave="retract",archive_bytes=len(blob),archive_sha256=sha,pack_ns=mid-t,restore_ns=end-mid,folded_bytes=folded.tensor_bytes(),dense_bytes=dense.numel()*dense.element_size(),weight_delta=err,ledger=ledger.report(),raw=report))
            return dict(seed=seed,vocab=len(vocab),stages=stages,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s=dict(seed=r["seed"],vocab=r["vocab"],stages=[dict(**{k:v for k,v in x.items() if k not in ("raw","teacher_receipts")},old_exact=sum(r["completed_exact"] for r in x["raw"]["rows"] if r["split"]=="old_holdout"),new_exact=sum(r["completed_exact"] for r in x["raw"]["rows"] if r["split"]=="new_holdout"),free_ticks=x["raw"]["physical_ticks"]) for x in r["stages"]],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

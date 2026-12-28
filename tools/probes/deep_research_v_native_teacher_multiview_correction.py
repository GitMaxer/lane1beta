#!/usr/bin/env python3
"""Actual native correction with retained original and refreshed teacher multiview."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,feature_coordinates,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.native_source_gate import parse_source_key
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
FAMILIES=FAMILIES+(("workshop",("hammer","drill","saw","clamp","screw","nail","wrench","file")),)
SEEDS=SEEDS+(4277,)
@torch.no_grad()
def run(path,f):
    seed=SEEDS[f];context,objects=FAMILIES[f];original=list(zip(objects[:4],VALUES[:4]));corrections=list(zip(objects[:2],VALUES[4:6]));current=corrections+original[2:]
    with tempfile.TemporaryDirectory(prefix="lane-native-correction-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            def cases(facts,wave,train=True):
                pairs=[];items=[]
                for j,(o,v) in enumerate(facts):
                    p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                    if len(y)!=1 or y[0] in q:raise RuntimeError("target in query")
                    pairs.append(TokenizedDialogPair("native-context-correction",q,y))
                    items.append(SequenceCase(f"{seed}:wave{wave}:{j}",f"{seed}:wave{wave}:{j}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,)))
                start=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]) if train else {"spiking_token_updates":0}
                ticks=core.chemistry.tick-start;core.life.hippo.theta.configure("token",3.)
                caps=[];rec=[]
                for a in items:
                    cap,r=capture_teacher_positions(core,a);rec.append(r)
                    if len(cap.features):w=torch.where(cap.targets==core.eos_token_id,.25,1.).double();caps.append((cap,w,receipt(cap,w)))
                if len(caps)!=len(facts):raise RuntimeError("missing actual teacher")
                return caps,dict(ticks=ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),updates=stat["spiking_token_updates"])
            def get_native_episodes():
                h=core.life.hippo.episodic;rows=[]
                for ep in h.episodes:
                    pl=ep[5]
                    if "key" not in pl:continue
                    rows.append(dict(source=list(parse_source_key(pl)),targets=list(pl["target_ids"]),episode=pl["dht_episode_id"]))
                return rows
            def evaluate(arm,facts,folded,previous=None):
                loop=core.spiking_language_loop;w=loop.w_projector.detach().clone();loop.w_projector.copy_(folded.materialize());tests=[]
                for j,(o,v) in enumerate(facts):
                    target=tuple(core.encode_text(v))+(core.eos_token_id,)
                    for k,p in (("exact",source(context,o)),("para",paraphrase(context,o))):
                        tests.append(SequenceCase(f"{seed}:{arm}:{j}:{k}",f"{seed}:{arm}:{j}:{k}",p,"old_holdout",target))
                try:report=score_closed_loop(core,tuple(tests),max_tokens=3)
                finally:loop.w_projector.copy_(w)
                rows=report["rows"];out={}
                for j,r in enumerate(rows):
                    k=j//2;kind="correction" if k<2 else "retained";expected=tuple(core.encode_text(facts[k][1]))+(core.eos_token_id,)
                    old=tuple(core.encode_text(original[k][1]))+(core.eos_token_id,)
                    z=out.setdefault(kind,{"n":0,"exact":0,"old_exact":0,"first_correct":0})
                    z["n"]+=1;z["exact"]+=int(r["completed_exact"]);z["old_exact"]+=int(tuple(r["decision_ids"])==old and r["learned_eos"]);z["first_correct"]+=int(r["first_correct"])
                return dict(arm=arm,groups=out,physical_ticks=report["physical_ticks"],raw=report)
            old,old_cost=cases(original,1);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);ledger=WeightedTeacherLedger(vocab,feature_coordinates(loop),loop.d_features,ridge=.01)
            fold_old=ledger.revise(add=tuple(old),expected_sha256=ledger.sha256());old_blob=pack(ledger);old_sha=hashlib.sha256(old_blob).hexdigest();old_eps=get_native_episodes();pre=evaluate("pre",original,fold_old)
            new,new_cost=cases(corrections,2);new_eps=get_native_episodes();retained,refresh_cost=cases(original[2:],3,train=False)
            if refresh_cost["ticks"] or get_native_episodes()!=new_eps:raise RuntimeError("retained re-encoding mutated native training/storage")
            # Native storage must have actually retained both old/corrected
            # source identities; no manual addresses or target routing.
            conflicts=[]
            for (o,oldv),(_,newv) in zip(original[:2],corrections,strict=True):
                src=core.encode_text(source(context,o));a=core.encode_text(oldv)+[core.eos_token_id];b=core.encode_text(newv)+[core.eos_token_id]
                aa=[r["episode"] for r in new_eps if r["source"]==src and r["targets"]==a];bb=[r["episode"] for r in new_eps if r["source"]==src and r["targets"]==b]
                if not aa or not bb or set(aa)&set(bb):raise RuntimeError("native conflict receipt not observed")
                conflicts.append(dict(source=src,old_episodes=aa,new_episodes=bb))
            append=restore(old_blob,vocab,feature_coordinates(loop),old_sha);append_fold=append.revise(add=tuple(new),expected_sha256=append.sha256())
            revise=restore(old_blob,vocab,feature_coordinates(loop),old_sha);removed=tuple((a.case_id,d) for a,w,d in old[:2]);before=revise.sha256()
            try:revise.revise(retract=((old[0][0].case_id,"0"*64),),expected_sha256=before)
            except ValueError:pass
            else:raise RuntimeError("unauthenticated correction admitted")
            if revise.sha256()!=before:raise RuntimeError("failed correction mutated ledger")
            corrected=revise.revise(add=tuple(new),retract=removed,expected_sha256=before)
            keep=old[2:]+new;ref=fit_weighted(torch.cat([a.features for a,w,d in keep]),torch.cat([a.targets for a,w,d in keep]),vocab,ridge=.01,weights=torch.cat([w for a,w,d in keep]))
            if not torch.equal(ref,corrected.materialize()):raise RuntimeError("exact revised teacher reference mismatch")
            restored=restore(pack(revise),vocab,feature_coordinates(loop),hashlib.sha256(pack(revise)).hexdigest())
            if restored.sha256()!=revise.sha256() or not torch.equal(restored.solve().materialize(),corrected.materialize()):raise RuntimeError("corrected portable archive mismatch")
            # All post arms actual same native owner and new query panel; old
            # readout is a diagnostic control on updated physiology, not a
            # historical restoration or access to old facts through routing.
            refresh=restore(old_blob,vocab,feature_coordinates(loop),old_sha)
            final=refresh.revise(add=tuple(new+retained),retract=tuple((a.case_id,d) for a,w,d in old),expected_sha256=refresh.sha256())
            ref=fit_weighted(torch.cat([a.features for a,w,d in new+retained]),torch.cat([a.targets for a,w,d in new+retained]),vocab,ridge=.01,weights=torch.cat([w for a,w,d in new+retained]))
            if not torch.equal(final.materialize(),ref):raise RuntimeError("exact refreshed retained original-row reconstruction")
            mixed=restore(old_blob,vocab,feature_coordinates(loop),old_sha)
            # Fixed 0.5 weight for extra refreshed retained observations;
            # only conflicting old source rows retracted. No test tuning.
            extra=[]
            for cap,w,_ in retained:
                ww=w*.5;extra.append((cap,ww,receipt(cap,ww)))
            both=mixed.revise(add=tuple(new+extra),retract=removed,expected_sha256=mixed.sha256())
            keep=old[2:]+new+extra
            ref=fit_weighted(torch.cat([a.features for a,w,d in keep]),torch.cat([a.targets for a,w,d in keep]),vocab,ridge=.01,weights=torch.cat([w for a,w,d in keep]))
            if not torch.equal(ref,both.materialize()):raise RuntimeError("actual multiview exact reference")
            arms=[pre,evaluate("old_readout_after_native_update",current,fold_old),evaluate("append_only",current,append_fold),evaluate("exact_retract",current,corrected),evaluate("reencoded_retained",current,final),evaluate("retained_multiview",current,both)]
            return dict(seed=seed,family=context,old_cost=old_cost,new_cost=new_cost,retained_refresh_cost=refresh_cost,conflicts=conflicts,old_episode_count=len(old_eps),new_episode_count=len(new_eps),old_archive_bytes=len(old_blob),append_archive_bytes=len(pack(append)),retracted_archive_bytes=len(pack(revise)),refreshed_archive_bytes=len(pack(refresh)),multiview_archive_bytes=len(pack(mixed)),row_states={"old":len(old),"append":append.report(),"retracted":revise.report(),"refreshed":refresh.report(),"multiview":mixed.report()},arms=arms,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);r=run(a.assets,a.family);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for x in r["arms"]:x.pop("raw")
    (d/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(r)
if __name__=="__main__":main()

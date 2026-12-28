#!/usr/bin/env python3
"""Actual native eventless teacher-EOS physical recovery, source-only dwell choice."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import FAMILIES,VALUES,source,para
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.recovery_rollout_receipt import validate_recovery_rollout
from ziwago.evaluation.native_generation_probe import GenerationCase,_observe_raw_eos,_native_clock,score_raw_generation
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

@contextmanager
def pacing(core,extra,rows):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(q,prefix,pos,*args,**kw):
        kw["mesh_recovery_extra_windows"]=extra;start=core.chemistry.tick
        result=native(q,prefix,pos,*args,**kw);ids,logits,out,l5=result;loop=core.spiking_language_loop
        rows.append(dict(pos=pos,prefix=list(prefix),ticks=core.chemistry.tick-start,eventful=loop.last_spike_nonzero,zonal_spikes=int(getattr(loop,"last_zonal_spike_count",0)),mesh_winners=int(getattr(loop,"last_mesh_winner_count",0)),dwell=dict(getattr(out,"dwell_telemetry",{}) or {})))
        return result
    setattr(core,name,watch)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)
@torch.no_grad()
def actual_recovery_free(core,cases,extra,*,mode="native",max_tokens=3):
    rows=[];obs=[];used=0;before=data_sha256(core.export_runtime_state())
    for c in cases:
        row=[];tick=_native_clock(core);gc=GenerationCase(c.case_id,c.family_id,c.prompt,(core.decode_tokens(list(c.target_ids[:-1])).strip(),))
        with core.evaluation_context():
            with pacing(core,extra,row):
                with _observe_raw_eos(core,strict=True) as receipts:
                    native=core.pure_neural_generate_response(c.prompt,max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=extra,release_adaptation=False,**({"query_preparation_mode":mode} if mode!="native" else {}))
            elapsed=_native_clock(core)-tick
            if mode!="native" and native.get("query_preparation_mode")!=mode:raise RuntimeError("actual recovery query mode mismatch")
            verified=validate_recovery_rollout(core,gc,native,receipts,start_tick=tick,end_tick=tick+elapsed,max_tokens=max_tokens,extra_windows=extra,dwell_rows=[v["dwell"] for v in row])
            r=score_raw_generation(gc,native,eos_token_id=core.eos_token_id,physical_ticks=elapsed,max_tokens=max_tokens,expected_vocab_count=len(core.spiking_language_loop.token_ids))
            r.update(verified);r["expected_ids"]=c.target_ids;r["completed_exact"]=tuple(r["decision_ids"])==c.target_ids and r["learned_eos"] and not r["eventless_decisions"];r["first_correct"]=bool(r["decision_ids"] and r["decision_ids"][0]==c.target_ids[0]);r["recovery"]=native["mesh_recovery"]
            rows.append(r);obs.extend(row);used+=elapsed
        if _native_clock(core)!=tick:raise RuntimeError("actual recovery rollback clock")
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual recovery owner rollback")
    return dict(rows=rows,exact=sum(r["completed_exact"] for r in rows),first_correct=sum(r["first_correct"] for r in rows),learned_eos=sum(r["learned_eos"] for r in rows),eventless=sum(bool(r["eventless_decisions"]) for r in rows),physical_ticks=used),obs

@torch.no_grad()
def run(path,f,frozen=None):
    seed=(4349,4357)[f];contexts,objects=FAMILIES[f];facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    with tempfile.TemporaryDirectory(prefix="lane-eos-recovery-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;pairs=[];cases=[]
            for j,(c,o,v) in enumerate(facts):
                p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                pairs.append(TokenizedDialogPair("native-pair-context",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            start=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-start
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);stock=loop.w_projector.detach().clone()
            trials={};caps_by={}
            for extra in ((0,1,2,4) if frozen is None else tuple(sorted(set((0,frozen))))):
                caps=[];receipts=[];obs=[]
                for c in cases:
                    row=[]
                    with pacing(core,extra,row):a,r=capture_teacher_positions(core,c)
                    caps.append(a);receipts.append(r);obs.extend(row[1:])
                trials[extra]=dict(first=sum(v["eventful"] and v["pos"]==0 for v in obs),eos=sum(v["eventful"] and v["pos"]==1 for v in obs),physical_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in receipts),native_teacher=obs);caps_by[extra]=caps
                print(seed,extra,trials[extra]["first"],trials[extra]["eos"],flush=True)
            selected=max(trials,key=lambda e:(trials[e]["eos"],trials[e]["first"],-trials[e]["physical_ticks"],-e)) if frozen is None else frozen
            tests=[]
            for j,(c,o,v) in enumerate(facts):
                expected=tuple(core.encode_text(v))+(core.eos_token_id,)
                for k,p in (("exact",source(c,o)),("para",para(c,o))):tests.append(SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",expected))
            results={}
            for extra in sorted(set((0,selected))):
                caps=caps_by[extra];x=torch.cat([v.features for v in caps]);y=torch.cat([v.targets for v in caps])
                if not len(x):continue
                w=fit_weighted(x,y,vocab,ridge=.01);loop.w_projector.copy_(w);obs=[]
                r,obs=actual_recovery_free(core,tuple(tests),extra)
                results[extra]=dict(raw=r,physical=obs)
                loop.w_projector.copy_(stock)
            return dict(seed=seed,selected=selected,native_training_ticks=train_ticks,training_updates=stat["spiking_token_updates"],trials=trials,results=results)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    cal=run(a.assets,0);(d/"calibration.json").write_text(json.dumps(cal,indent=2,allow_nan=False)+"\n")
    reserve=run(a.assets,1,cal["selected"]);(d/"reserve.json").write_text(json.dumps(reserve,indent=2,allow_nan=False)+"\n")
    def summarize(r):
        return dict(selected=r["selected"],training_ticks=r["native_training_ticks"],teacher={k:{i:v for i,v in t.items() if i!="native_teacher"} for k,t in r["trials"].items()},free={k:dict(exact=v["raw"]["exact"],first=v["raw"]["first_correct"],learned_eos=v["raw"]["learned_eos"],eventless=v["raw"]["eventless"],physical_ticks=v["raw"]["physical_ticks"]) for k,v in r["results"].items()})
    s=dict(calibration=summarize(cal),reserve=summarize(reserve),release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()

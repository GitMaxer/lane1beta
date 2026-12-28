#!/usr/bin/env python3
"""Actual native existing ordered-residual query modes on exact native prefill collision."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import FAMILIES,VALUES,source
from ziwago.research.native_continual import SequenceCase,capture_training_sequence
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
@contextmanager
def observe(core,rows):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(q,prefix,pos,*args,**kw):
        result=native(q,prefix,pos,*args,**kw);ids,logits,out,l5=result;loop=core.spiking_language_loop
        frames=out.zone_event_frames
        row=dict(pos=pos,prefix=list(prefix),q=q.detach().cpu().clone(),presented=out.presented_input.detach().cpu().clone(),
                 zone_sha=data_sha256([f.spikes_by_zone for f in frames]),mesh_sha=data_sha256([f.mesh_activity for f in frames]),mesh_final_sha=data_sha256([f.mesh_final_source for f in frames]),
                 feature=loop.decoder_input(loop.last_features).detach().cpu().clone(),eventful=loop.last_spike_nonzero,ticks=len(frames),
                 native_sources=list(core._last_pool_c_meta.get("mesh_source_episode_ids",[])),native_recalled=list(core._last_pool_c_meta.get("recalled_episode_ids",[])))
        rows.append(row);return result
    setattr(core,name,watch)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)
@torch.no_grad()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    seed=4357;contexts,objects=FAMILIES[1];facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    with tempfile.TemporaryDirectory(prefix="lane-context-collision-") as directory:
        core=construct(a.assets,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;pairs=[];cases=[]
            for j,(c,o,v) in enumerate(facts):
                p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                pairs.append(TokenizedDialogPair("native-pair-context",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-t
            core.life.hippo.theta.configure("token",3.)
            modes={};teacher_ticks=0
            for mode in ("native","consistent","angle_control"):
                rr=[]
                for c in cases[:2]:
                    obs=[]
                    with observe(core,obs):cap=capture_training_sequence(core,c,query_preparation_mode=mode)
                    teacher_ticks+=cap.physical_ticks+sum(v["ticks"] for v in obs[:1])
                    rr.append(obs[1])
                x,y=rr
                def diff(k):return dict(raw_equal=torch.equal(x[k],y[k]),max_abs=float((x[k]-y[k]).abs().max()),cosine=float(torch.nn.functional.cosine_similarity(x[k].flatten(),y[k].flatten(),dim=0)),sha=[data_sha256(v[k]) for v in rr])
                modes[mode]=dict(q=diff("q"),presented=diff("presented"),feature=diff("feature"),zone_equal=x["zone_sha"]==y["zone_sha"],mesh_equal=x["mesh_sha"]==y["mesh_sha"],eventful=[v["eventful"] for v in rr],ticks=[v["ticks"] for v in rr],native_sources=[v["native_sources"] for v in rr])
            s=dict(actual_training_ticks=train_ticks,training_updates=stat["spiking_token_updates"],teacher_distribution_ticks_plus_observed_exploratory_distribution=teacher_ticks,bpe_equal=core.encode_text(cases[0].prompt)==core.encode_text(cases[1].prompt),target_ids=[c.target_ids[0] for c in cases[:2]],modes=modes,release_permitted=False)
            (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
        finally:core.close()
if __name__=="__main__":main()

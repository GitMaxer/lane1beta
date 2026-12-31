"""Existing native trainer acquisition prerequisite; no score intervention."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

SEEDS=(10481,10487)
OLD=(("The lamp identified as quartz has a recorded color. Name it.","white"),
     ("What color was assigned to the quartz lamp?","white"),
     ("The lamp identified as obsidian has a recorded color. Name it.","black"),
     ("What color was assigned to the obsidian lamp?","black"))
OLD_HELD=(("State the recorded color of the quartz lamp.","white"),("Identify the specified obsidian lamp color.","black"))
STATES=(("falling","low","red"),("falling","high","blue"),("rising","low","green"),("rising","high","yellow"))
TRAIN_T=("The recorded trend is {} and the warning is {}. Give its assigned label.",
         "Instrument reading: {} trend, {} warning. State the assigned label.")
HELD_T=("Which label belongs to a {} trend with a {} warning?",
        "Classify the reported condition: warning is {}; trend is {}.")

def test_rows(core,rows,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    out=[]
    for prompt,target in rows:
        restore()
        teacher=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True)
        if teacher.get("available"):
            t=teacher["token_rank_trace"][0];term=teacher.get("termination",{})
            teach=dict(event=t["mesh_event_available"],target_rank=t["target_rank_in_evaluated_distribution"],
                       candidate_count=t["candidate_count"],top1=t["correct_top1"],eos=term.get("correct"),
                       physical_ticks=teacher.get("measured_physical_ticks",0))
        else:teach=dict(available=False,reason=teacher.get("reason"),physical_ticks=0)
        restore()
        start=int(core.chemistry.tick)
        with core.evaluation_context():
            response=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,
                          beam_width=1,branch_factor=1,release_adaptation=False)
            ticks=int(core.chemistry.tick)-start
        exp=core.encode_text(target);actual=response.get("selected_surface_token_ids",[])
        eos=bool(response.get("stopped_by_learned_eos"))
        out.append(dict(source=sha256(prompt.encode()).hexdigest(),target=exp,teacher=teach,
                        free_ids=actual,free_eos=eos,free_correct=actual==exp and eos,
                        finish=response.get("generation_finish_reason"),free_physical_ticks=ticks))
    restore()
    return out

def trial(core,seed,torch):
    core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T]
    held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    assert all(len(core.encode_text(t))==1 for _,t in OLD+OLD_HELD+tuple(train)+tuple(held))
    assert not {p for p,t in train}&{p for p,t in held}
    waves=[];training_ticks=0
    def wave(rows,i,stage):
        nonlocal training_ticks
        pairs=[TokenizedDialogPair("purple-p132-"+stage+"-"+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
        start=int(core.chemistry.tick)
        r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules="spiking,hippocampus")
        ticks=int(core.chemistry.tick)-start;training_ticks+=ticks
        waves.append(dict(stage=stage,wave=i,ticks=ticks,**{k:r.get(k) for k in ("spiking_token_updates","spiking_mesh_winner_tokens","spiking_eventless_tokens","spiking_zonal_spike_count","spiking_mesh_winner_count","spiking_readout_update_norm_sum","spiking_readout_applied_delta_norm_sum","physiology_blocked_pairs","hippocampal_episodes_trained")}))
        print(seed,stage,i,ticks,waves[-1]["spiking_token_updates"],flush=True)
    for i in range(2):wave(OLD,i+1,"old")
    old=train_eval=test_rows(core,OLD,torch);old_h=test_rows(core,OLD_HELD,torch)
    for i in range(3):wave(train,i+3,"new")
    new_train=test_rows(core,train,torch);new_hold=test_rows(core,held,torch)
    old_after=test_rows(core,OLD,torch);old_held_after=test_rows(core,OLD_HELD,torch)
    def score(q):return sum(r["free_correct"] for r in q)
    old_gate=score(old)==4
    gate=old_gate and score(new_train)>=6 and score(new_hold)>=6 and all(not a["free_correct"] or b["free_correct"] for a,b in zip(old,old_after))
    groups=dict(old_before=old,old_held_before=old_h,new_train=new_train,new_held=new_hold,old_after=old_after,old_held_after=old_held_after)
    evaluation_ticks=sum(r["teacher"]["physical_ticks"]+r["free_physical_ticks"] for group in groups.values() for r in group)
    gate=gate and sum(w["spiking_token_updates"] or 0 for w in waves)>0
    return dict(seed=seed,training_ticks=training_ticks,evaluation_ticks=evaluation_ticks,waves=waves,groups=groups,
                old_gate=old_gate,gate=bool(gate),scores={k:score(v) for k,v in groups.items()})

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed,torch)
        a.out.write_text(json.dumps(dict(scope="P132_native_training_acquisition_prerequisite",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()

"""Actual native read-only proof writer on the isolated owner-bound runtime."""
from pathlib import Path
import argparse, json, random
from hashlib import sha256
import numpy as np
from .session import Session, QueryPlan, QuerySpec, Snapshot, digest
from ..purple_vsa2_prospective_owner_p348.birth import ASSETS, OLD, OLD_HELD, A
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def rngpin(torch):
    n=np.random.get_state()
    return digest([sha256(repr(random.getstate()).encode()).hexdigest(),
                   sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),
                   sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest()])

def capture(core,torch,seed,runtime):
    import ziwago.cortex.spiking_language as sl
    loop=core.spiking_language_loop
    queries=[*OLD_HELD, *A[:2], ("An unknown lamp has no confirmed color.",None)]
    specs=[]
    for p,t in queries:
        core.encode_text(p)
        target=None if t is None else tuple(core.encode_text(t))
        specs.append(QuerySpec("old" if t is not None else "negative",p,target))
    plan=QueryPlan.create(specs)
    initial=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    owner=digest(["local native owner",seed,initial,runtime])
    # Exact per-loop closure; no local A and identity score hook only.
    zero=digest("no local adapter")
    logged=[];ticks=0
    def read():
        assert core.spiking_language_loop is loop
        return Snapshot(owner,data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})),rngpin(torch),
                        data_sha256(loop.w_projector),zero,runtime)
    def predict(o,out,features,scores):
        assert o is loop and len(scores.shape)==1 and scores.numel()==50257
        h=sha256(scores.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
        logged.append(dict(pos=len(logged),active=False,base=h,logits=h,native_event=bool(loop.last_spike_nonzero)))
        return scores
    binding=sl.bind_experimental_local_readout(loop,predict,lambda o:zero)
    try:
        start=read()
        def run(prompt):
            nonlocal ticks
            logged.clear();clock=int(core.chemistry.tick)
            with core.evaluation_context():
                response=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False)
                ticks+=int(core.chemistry.tick)-clock
            row=dict(actual=response.get("selected_surface_token_ids",[]),eos=bool(response.get("stopped_by_learned_eos")),finish=response.get("generation_finish_reason"))
            if logged:row["score"]=[dict(r)for r in logged]
            return row
        session=Session(plan,start,"baseline",read,run,expected_plan=plan.sha)
        for _ in plan.specs:session.step()
        bundle=session.finish()
        groups=session.verify(bundle,expected_snapshot=start,expected_phase="baseline",expected_plan=plan.sha)
        assert read()==start
        return dict(seed=seed,runtime=runtime,state=vars(start),plan=plan.sha,bundle_digest=digest(bundle),
                    physical_ticks=ticks,groups=groups,verified=True)
    finally:sl.unbind_experimental_local_readout(loop,binding)

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    runtime=runtime_package_sha256(a.root);assert runtime==("9c9ca27b3d97e34e768c68e101c5174cf38f74789ee6baea9f83435c305d7978",233)
    assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        if a.checkpoint:
            obj=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
            assert obj["seed"]==seed
            core.load_runtime_state(obj["state"],remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(obj["torch"]);np.random.set_state(obj["numpy"]);random.setstate(obj["random"])
            assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==obj["pin"]
            del obj
        warm_ticks=0
        if not a.checkpoint:
            # Fresh controls require a native learned vocabulary. Fixed two
            # old corpus waves, not selected by any answer.
            from ziwago.app.data import TokenizedDialogPair
            loop=core.spiking_language_loop;loop.projector_optimizer="sgd";loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
            for i in (1,2):
                pairs=[TokenizedDialogPair("p351-"+str(j),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for j,(q,t)in enumerate(OLD)]
                start=int(core.chemistry.tick)
                core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules="spiking,hippocampus")
                warm_ticks+=int(core.chemistry.tick)-start
        r=capture(core,torch,seed,runtime[0]);r["warmup_physical_ticks"]=warm_ticks
        a.out.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()

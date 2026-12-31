import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .registration import appended_rms
from ..purple_vsa2_native_acquisition_p132.native import OLD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_slot_bundle import extend_native_vocabulary
SEEDS=(11717,11719)
def h(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='rmsprop';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    assert not loop.token_ids;oldids=tuple(dict.fromkeys([core.eos_token_id,*[core.encode_text(x)[0] for x in ('white','black','red','blue','green','yellow')]]));loop.ensure_tokens(oldids)
    ticks=0;update=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def snap():return (core.export_runtime_state(),digest(),torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    def restore(b):
        x,p,t,n,r=b;core.load_runtime_state(x,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(t);np.random.set_state(n);random.setstate(r);assert digest()==p
    def physical(prompt,n=4):
        nonlocal ticks
        q=core.compute_stimulus_vec64(core.encode_text(prompt));fs=[]
        for i in range(n):out=core._single_tick_cortical_step(q,hippocampal_learning_override=False);fs.extend(out.zone_event_frames)
        z=copy.copy(out);z.zone_event_frames=tuple(fs);z.language_onset=True;ticks+=n;return z
    core.life.training_active=True
    for wave in range(8):
        for prompt,target in OLD:
            out=physical(prompt);loop=core.spiking_language_loop;tok=core.encode_text(target)[0];loop.predict(out,loop.token_ids);r=loop.learn(out,tok,loop.token_ids,task_modulation=core._language_learning_gain(),modulators=core.modulator_bundle());update+=bool(r.get('updated'))
    core.life.training_active=False;B=snap();loop=core.spiking_language_loop;oldW=loop.w_projector.detach().clone();prior=loop._projector_rms_state.detach().clone();assert update>0 and bool((prior>0).any())
    allids=[t for t in sorted(core._id_to_token_raw) if t not in oldids];random.Random(seed+1).shuffle(allids);results=[]
    for n in (32,256,4096):
        arms={};new=allids[:n]
        for arm in ('guarded','retained'):
            restore(B);loop=core.spiking_language_loop;clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));extend_native_vocabulary(core,new,authorized=True)
            assert clocks==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert torch.equal(loop.w_projector[:,:len(oldids)],oldW);assert torch.equal(loop._projector_rms_state,prior)
            if arm=='retained':loop._projector_rms_state=appended_rms(loop,oldids)
            w=loop.w_projector.detach().clone();before=h(w);core.life.training_active=True
            for i,(prompt,target) in enumerate(OLD*2):
                out=physical(prompt);tok=core.encode_text(target)[0];logits=loop.predict(out,loop.token_ids);feature=loop.last_features.clone();r=loop.learn(out,tok,loop.token_ids,task_modulation=core._language_learning_gain(),modulators=core.modulator_bundle())
                if r.get('updated'):break
            core.life.training_active=False
            if not r.get('updated'):arms[arm]=dict(event=False,attempts=i+1);continue
            post=loop._projector_rms_state.detach();read=loop.decoder_input(feature).to(w);error=loop.last_token_error.to(w);col_sq=(read.square().sum()/max(1.,float(read.numel())))*error.square();decay=loop.projector_rms_decay;expected=torch.zeros_like(post)
            if arm=='retained':expected[:len(oldids)]=prior
            expected.mul_(decay).add_(col_sq.to(expected),alpha=1-decay);assert torch.equal(post,expected)
            delta=loop.w_projector-w
            arms[arm]=dict(event=True,attempts=i+1,W_before=before,feature=h(feature),logit=h(logits),error=h(error),frame=[h(x.mesh_final_source) for x in out.zone_event_frames],post_old_rms=post[:len(oldids)].tolist(),post_new_rms_hash=h(post[len(oldids):]),new_delta_hash=h(delta[:,len(oldids):]),old_delta_norm=float(delta[:,:len(oldids)].norm()),old_rms_norm=float(post[:len(oldids)].norm()),old_delta_max=float(delta[:,:len(oldids)].abs().max()))
        a,b=arms.values();assert a['event']==b['event']
        if a['event']:
            for key in ('attempts','W_before','feature','logit','error','frame','post_new_rms_hash','new_delta_hash'):assert a[key]==b[key],key
            assert a['post_old_rms']!=b['post_old_rms']
        results.append(dict(new=n,arms=arms));print(seed,n,{k:(v.get('old_delta_norm'),v.get('old_rms_norm')) for k,v in arms.items()},flush=True)
    restore(B);return dict(seed=seed,ticks=ticks,actual_local_updates=update,oldids=list(oldids),prior=prior.tolist(),rows=results,gate=all(r['arms']['guarded']['event'] for r in results))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P243_registration_rms',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

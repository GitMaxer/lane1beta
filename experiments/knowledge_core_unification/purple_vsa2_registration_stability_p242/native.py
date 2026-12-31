import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .registration import append_only
from ..purple_vsa2_native_acquisition_p132.native import OLD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_slot_bundle import extend_native_vocabulary
SEEDS=(11693,11703)
def h(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    assert not loop.token_ids;oldids=tuple(dict.fromkeys([core.eos_token_id,*[core.encode_text(x)[0] for x in ('white','black','red','blue','green','yellow')]]));loop.ensure_tokens(oldids);assert tuple(loop.token_ids)==oldids
    ticks=0;update=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def snap():return (core.export_runtime_state(),digest(),torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    def restore(b):
        x,p,t,n,r=b;core.load_runtime_state(x,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(t);np.random.set_state(n);random.setstate(r);assert digest()==p
    def physical(prompt,n,onset=True):
        nonlocal ticks
        q=core.compute_stimulus_vec64(core.encode_text(prompt));fs=[]
        for i in range(n):out=core._single_tick_cortical_step(q,hippocampal_learning_override=False);fs.extend(out.zone_event_frames)
        z=copy.copy(out);z.zone_event_frames=tuple(fs);z.language_onset=onset;ticks+=n;return z
    # Direct native local learning on a small installed vocabulary, true physical frames.
    core.life.training_active=True
    for wave in range(6):
        for prompt,target in OLD:
            out=physical(prompt,4);tok=core.encode_text(target)[0];loop=core.spiking_language_loop;loop.predict(out,loop.token_ids);r=loop.learn(out,tok,loop.token_ids,task_modulation=core._language_learning_gain(),modulators=core.modulator_bundle());update+=bool(r.get('updated'))
    core.life.training_active=False;B=snap();loop=core.spiking_language_loop;oldW=loop.w_projector.detach().clone();before_norm=oldW.norm(dim=0);assert update>0 and bool((before_norm-1).abs().max()>1e-6)
    def eval_rows():
        out=[];state=snap()
        for prompt,target in OLD:
            restore(state);loop=core.spiking_language_loop
            with core.evaluation_context():
                z=physical(prompt,4);f=loop.cortical_features(z);live=bool(loop.last_spike_nonzero);old=f.to(loop.w_projector)@loop.w_projector[:,:len(oldids)].contiguous();full=f.to(loop.w_projector)@loop.w_projector;j=loop.token_to_col[core.encode_text(target)[0]]
                out.append(dict(source=sha256(prompt.encode()).hexdigest(),feature=h(f),event=live,frames=[h(x.mesh_final_source) for x in z.zone_event_frames],old_logits=old.detach().cpu().tolist(),full_old_logits=full[:len(oldids)].detach().cpu().tolist(),old_rank=1+int((old>old[j]).sum()) if live else None,full_rank=1+int((full>full[j]).sum()) if live else None))
        restore(state);return out
    reference=eval_rows();assert any(x['event'] for x in reference);allids=[t for t in sorted(core._id_to_token_raw) if t not in oldids];random.Random(seed+1).shuffle(allids);results=[]
    for n in (32,256,4096):
        new=allids[:n];arms={};native_new=None
        for arm in ('native','guarded','append'):
            restore(B);loop=core.spiking_language_loop;clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));
            if arm=='native':loop.ensure_tokens(new)
            elif arm=='guarded':extend_native_vocabulary(core,new,authorized=True)
            else:append_only(loop,new)
            assert clocks==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert tuple(loop.token_ids[:len(oldids)])==oldids and tuple(loop.token_ids[len(oldids):])==tuple(new);now=loop.w_projector.detach();delta=float((now[:,:len(oldids)]-oldW).abs().max());renorm=oldW/before_norm[None].clamp_min(1e-12);predicted=float((now[:,:len(oldids)]-(renorm if arm=='native' else oldW)).abs().max());assert predicted<5e-7
            if arm=='native':native_new=now[:,len(oldids):].clone();new_column_error=0.
            else:new_column_error=float((now[:,len(oldids):]-native_new).abs().max());assert new_column_error<1e-6
            rr=eval_rows();assert all((a['feature'],a['event'],a['frames'])==(b['feature'],b['event'],b['frames']) for a,b in zip(reference,rr));drift=max(max(abs(a-b) for a,b in zip(x['old_logits'],y['old_logits'])) for x,y in zip(reference,rr));arms[arm]=dict(old_W_delta=delta,old_logit_drift=drift,renorm_attribution_error=predicted,new_hash=h(now[:,len(oldids):]),new_column_error=new_column_error,full_old_logit_drift=max(max(abs(a-b) for a,b in zip(x['full_old_logits'],y['full_old_logits'])) for x,y in zip(reference,rr)),old_norms=now[:,:len(oldids)].norm(dim=0).tolist(),rows=rr)
        assert arms['guarded']['old_W_delta']==0 and arms['guarded']['old_logit_drift']==0;assert arms['append']['new_column_error']<1e-6;assert arms['append']['old_W_delta']==0 and arms['append']['old_logit_drift']==0 and arms['native']['old_W_delta']>0;results.append(dict(new=n,arms=arms));print(seed,n,{k:(v['old_W_delta'],v['old_logit_drift']) for k,v in arms.items()},flush=True)
    restore(B);return dict(seed=seed,ticks=ticks,actual_local_updates=update,oldids=list(oldids),old_norms=before_norm.tolist(),reference=reference,rows=results,gate=all(r['arms']['native']['old_logit_drift']>0 for r in results))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P242_registration_stability',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

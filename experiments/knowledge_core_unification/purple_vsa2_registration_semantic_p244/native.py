import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_registration_rms_p243.registration import appended_rms
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_slot_bundle import extend_native_vocabulary
SEEDS=(11731,11743,11777)
def h(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='rmsprop';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    assert not loop.token_ids;oldids=tuple(dict.fromkeys([core.eos_token_id,*[core.encode_text(x)[0] for x in ('white','black','brown','orange','purple')]]));loop.ensure_tokens(oldids)
    newtrain=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];newheld=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    newtargets=tuple(dict.fromkeys(core.encode_text(t)[0] for _,t in newtrain));assert not set(newtargets)&set(oldids)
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
    def learn(rows):
        nonlocal update
        core.life.training_active=True;results=[]
        for prompt,target in rows:
            loop=core.spiking_language_loop;out=physical(prompt);tok=core.encode_text(target)[0];logits=loop.predict(out,loop.token_ids);r=loop.learn(out,tok,loop.token_ids,task_modulation=core._language_learning_gain(),modulators=core.modulator_bundle());update+=bool(r.get('updated'))
            results.append(dict(event=bool(r.get('updated')),feature=h(loop.last_features),logits=h(logits),frames=[h(x.mesh_final_source) for x in out.zone_event_frames],rank=1+int((logits>logits[loop.token_to_col[tok]]).sum()) if r.get('updated') else None))
        core.life.training_active=False;return results
    def evaluate(groups):
        state=snap();out={}
        for name,rows in groups.items():
            rr=[]
            for prompt,target in rows:
                restore(state);loop=core.spiking_language_loop
                with core.evaluation_context(),without_prediction_credit(loop):
                    z=physical(prompt);logits=loop.predict(z,loop.token_ids);tok=core.encode_text(target)[0];live=bool(loop.last_spike_nonzero);j=loop.token_to_col.get(tok);rank=1+int((logits>logits[j]).sum()) if live and j is not None else None
                    rr.append(dict(source=sha256(prompt.encode()).hexdigest(),event=live,rank=rank,winner=loop.token_ids[int(logits.argmax())] if live else None,feature=h(loop.last_features),frames=[h(x.mesh_final_source) for x in z.zone_event_frames],old_rank=1+int((logits[:len(oldids)]>logits[j]).sum()) if live and j is not None and j<len(oldids) else None,old_logits=logits[:len(oldids)].tolist()))
            out[name]=rr
        restore(state);return out
    def counts(g):return {k:sum(r['rank']==1 for r in v) for k,v in g.items()}
    for wave in range(16):learn(OLD)
    old=evaluate(dict(old=OLD,old_held=OLD_HELD));B=snap();loop=core.spiking_language_loop;oldW=loop.w_projector.detach().clone();prior=loop._projector_rms_state.detach().clone();assert update>0 and bool((prior>0).any())
    allids=[t for t in sorted(core._id_to_token_raw) if t not in oldids and t not in newtargets];random.Random(seed+1).shuffle(allids);new=[*newtargets,*allids[:256-len(newtargets)]]
    groups=dict(old=OLD,old_held=OLD_HELD,new=newtrain,new_held=newheld);arms={}
    for arm in ('guarded','retained'):
        restore(B);loop=core.spiking_language_loop;extend_native_vocabulary(core,new,authorized=True);assert torch.equal(loop.w_projector[:,:len(oldids)],oldW)
        if arm=='retained':loop._projector_rms_state=appended_rms(loop,oldids)
        waves=[];ev=[];r=evaluate(groups);ev.append(dict(wave=0,scores=counts(r),rows=r));initial=h(loop.w_projector)
        for i in range(1,13):
            rows=learn(newtrain);waves.append(rows)
            if i in (1,3,6,12):
                r=evaluate(groups);ev.append(dict(wave=i,scores=counts(r),rows=r));print(seed,arm,i,counts(r),flush=True)
        arms[arm]=dict(initial_W=initial,waves=waves,evaluations=ev,old_delta=float((loop.w_projector[:,:len(oldids)]-oldW).norm()))
    a,b=arms.values();assert a['initial_W']==b['initial_W'] and a['evaluations'][0]==b['evaluations'][0]
    for x,y in zip(a['waves'][0],b['waves'][0]):
        assert x['event']==y['event'] and x['feature']==y['feature'] and x['frames']==y['frames']
        if x['event']:
            assert x['logits']==y['logits'];break
    oldqual=counts(old);a1=a['evaluations'][-1]['scores'];b1=b['evaluations'][-1]['scores'];gate=(oldqual['old']==4 and oldqual['old_held']==2 and b1['old']==4 and b1['old_held']==2 and b1['new']>=a1['new'] and b1['new_held']>=a1['new_held'] and b1['new']>=6 and b1['new_held']>=6)
    restore(B);return dict(seed=seed,ticks=ticks,actual_local_updates=update,oldids=list(oldids),newids=new,prior=prior.tolist(),old=old,old_scores=oldqual,arms=arms,gate=gate)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P244_registration_semantic',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

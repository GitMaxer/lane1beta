"""M431 fixed sensory cue, frozen native weights, source-qualified rich field.
Current HMT3 + pre-existing experimental sidecar, isolated unreviewed 239
file package only. Extend actual dendritic tree with 256D Fourier afferent;
new branch contacts are initialized from existing branch weights and native
SDR projection, *before held data*, then frozen. Compare true learned
source against wrong object and coordinate-permuted dose-matched controls.
No decoder mask, no teacher enters input, no deployment or gate bypass.
"""
from __future__ import annotations
import argparse,json,random,hashlib,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from .benchmark_leaf_native_intervention import prepare
from .ordered_leaf_operator import bind_predicted_leaves
from .ordered_harmonic_binding import encode,FREQ
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .materialize_native_candidate import runtime_digest

def align(core,seed):
    fs=np.array(FREQ[:16]);angles=2*np.pi*(np.arange(256)[:,None]*fs[None,:]%256)/256;basis=np.stack((np.cos(angles),np.sin(angles)),-1).reshape(256,32)*np.sqrt(2/256)
    W=core.vsa_encoder.w_proj.detach().cpu().numpy();R=np.concatenate([W[:,m*256:(m+1)*256]@basis for m in range(8)],axis=1);info=[]
    for i,col in enumerate(core.moe_cortex.columns):
        stock=col.dendrite;assert stock.d==64;old=stock.w_syn.detach().clone();mask=stock.mask.detach().clone();d=FrozenSourceAfferent(stock,torch.ones(256,dtype=stock.w_syn.dtype),seed=seed+100+i,gain=.5);random_norm=float(torch.linalg.vector_norm(d.w_syn[:,64:]));desired=old.detach().cpu().numpy()@R;assigned=np.argmax(abs(desired),axis=0);w=np.zeros_like(desired);w[assigned,np.arange(256)]=desired[assigned,np.arange(256)];ratio=float(np.linalg.norm(w)/max(np.linalg.norm(desired),1e-12));w=w/max(np.linalg.norm(w),1e-12)*random_norm
        # Only new experimental contacts are initialized; stock native
        # branch topology and weights remain byte-identical.
        d.mask[64:]=torch.from_numpy(assigned).to(d.mask);d.w_syn[:,64:]=torch.from_numpy(w).to(d.w_syn);d._branch_mask_cache=None;d._branch_mask_key=None;d.set_rich(torch.zeros_like(d.rich),absent=True);col.dendrite=d
        assert torch.equal(d.w_syn[:,:64],old)and torch.equal(d.mask[:64],mask)
        info.append(dict(zone=i,alignment_fraction=ratio,extension_norm=float(torch.linalg.vector_norm(d.w_syn[:,64:])),random_reference_norm=random_norm,stock_unchanged=True))
    return info

def run(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        enc=core.vsa_encoder;owner,obs,accepted,chosen=prepare(enc,seed,assets)
        if not chosen:return dict(seed=seed,eligible=0,cases=[],test_ticks=0,warm_ticks=0)
        ids={i for _,_,x,y,*_ in chosen for i in(x,y)};ids.update(map(int,rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),64-len(ids),replace=False)));ids=tuple(sorted(ids));loop=core.spiking_language_loop;loop.ensure_tokens(ids)
        core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;loop.learning_enabled=False;core.moe_cortex.capture_zone_afferents=True;vocab=tuple(loop.token_ids);assert len(vocab)==64
        wp=pin(loop.w_projector);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);alignment=align(core,seed);frozen=[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns]
        cues={i:core.compute_stimulus_vec64([i]).detach().float().clone()for i in ids};warm=0
        for i in range(64):warm+=int(core._single_tick_cortical_step(cues[ids[i]],hippocampal_learning_override=False).zone_spikes.sum())
        cases=[];ticks=0
        def fvec(seq,u):
            b=bind_predicted_leaves(enc,(u,seq));x,y=encode(b,16);z=(y-x).ravel();n=np.linalg.norm(z)
            if n<=1e-12:raise ValueError('zero field')
            return z/n,b[1]
        for source,role,x,y,u,receipt,source_bins,target_bins in chosen:
            if not owner.verify(receipt,u,expected_owner=owner.owner):raise ValueError('stale field source')
            learned,pred=fvec(receipt.output,u);wrong=next((v for v in accepted if v[2]!=x and v[5].output!=receipt.output),None)
            if wrong is None:continue
            wrong_field,_=fvec(wrong[5].output,u);perm=rng.permutation(len(learned));fields={'zero':np.zeros_like(learned),'learned':learned,'wrong_object':wrong_field,'permuted':learned[perm]}
            assert all(abs(np.linalg.norm(z)-1)<1e-12 for k,z in fields.items()if k!='zero');cue=cues[x].clone();anchor=capture_native_checkpoint(core);metrics={};trajectories={};dose={}
            for name,field in fields.items():
                assert capture_native_checkpoint(core)==anchor
                with core.evaluation_context(strict_content=True):
                    for c in core.moe_cortex.columns:c.dendrite.set_rich(torch.as_tensor(field,dtype=c.dendrite.rich.dtype),absent=name=='zero')
                    # No cue change between arms: stock SLL input and full
                    # actual cortical path identical at the boundary.
                    loop=core.spiking_language_loop;life=core._require_life()
                    def step(z):
                        assert torch.equal(z,cue) # actual SLL call sees same 64D input
                        out=life.present(core,z,plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False,token_event_at_start=True)
                        if getattr(loop,'requires_language_onset',False):out.language_onset=True
                        return out
                    with without_prediction_credit(loop):scores,out=loop.step(cue.clone(),vocab,learn=False,cortical_step=step)
                    frames=out.zone_event_frames;assert len(frames)==life.cfg.ticks_per_token
                    sp=np.stack([f.spikes_by_zone.detach().cpu().numpy().copy()for f in frames]);mesh=np.stack([f.mesh_activity.detach().cpu().numpy().copy()for f in frames]);source_tags=np.stack([f.mesh_final_source.detach().cpu().numpy().copy()for f in frames]);branch=np.concatenate([c.dendrite.branch_v.detach().cpu().numpy().ravel().copy()for c in core.moe_cortex.columns]);router=np.stack([f.router_input.detach().cpu().numpy().copy()for f in frames]);score=scores.detach().cpu().numpy().copy();d=0.
                    for frame in frames:
                        if frame.zone_afferents is None:raise ValueError('actual measured afferent inputs required')
                        aff=frame.zone_afferents[:,0].detach().cpu().numpy();d+=sum(float(np.linalg.norm(a))**2*.25 for a in aff)
                    dose[name]=d if name!='zero'else 0.;trajectories[name]=(sp,mesh,source_tags,branch,router,score);ticks+=len(frames)
                assert capture_native_checkpoint(core)==anchor;assert frozen==[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns]
            # repeat actual learned branch from same source anchor using the
            # zero-arm exact checkpoint verified after every arm. Score target
            # is evaluated only now, never used to place/align contact weights.
            q=vocab.index(y);base=trajectories['zero'];teacher_exact=bool(np.array_equal(pred,target_bins))
            for name,vals in trajectories.items():
                s=vals[-1];margin=float(s[q]-np.max(np.delete(s,q)));metrics[name]=dict(margin=margin,target_rank=int(np.count_nonzero(s>s[q])+1),spikes=int(vals[0].sum()),spike_mse=float(np.mean((vals[0]-base[0])**2)),mesh_mse=float(np.mean((vals[1]-base[1])**2)),branch_mse=float(np.mean((vals[3]-base[3])**2)),source_changed=not np.array_equal(vals[2],base[2]),first_router_exact=bool(np.array_equal(vals[4][0],base[4][0])),score_delta_norm=float(np.linalg.norm(s-base[-1])),dose=dose[name])
            assert all(v['first_router_exact']for v in metrics.values());cases.append(dict(source=source,role=role,source_id=x,target_id=y,teacher_address_exact=teacher_exact,anchor=anchor.state['runtime_sha256'],fixed_sensory_cue=True,orthogonal_field_cos=float(learned@fields['permuted']),wrong_field_cos=float(learned@wrong_field),metrics=metrics,rollback_exact=True));print('case',seed,source,teacher_exact,{k:(v['margin'],v['target_rank'],v['branch_mse'],v['source_changed'])for k,v in metrics.items()},flush=True)
        assert wp==pin(core.spiking_language_loop.w_projector)and theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        return dict(seed=seed,eligible=len(accepted),cases=cases,physical_test_ticks=ticks,warm_ticks=64,warm_spikes=warm,align=alignment,projection_weights_fixed=True,registered_vocabulary=64)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();assets=args.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1);out=[]
    cand=runtime_digest(Path.cwd());assert cand==('aa37a9372d16966dd6f114901c7e9ffd789dd16ac79966ee1d04a58a5bbb84ed',239)
    for seed in (431101,431111,431121):
        r=run(seed,assets);out.append(r);print('panel done',seed,len(r['cases']),flush=True);tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(complete=len(out)==3,scope='isolated unqualified 239-file current HMT3+rich receiver, real observed learned leaf field at fixed stock cue, fixed branch extension, matched source controls, real spikes/mesh; no deployment',runtime=list(cand),panels=out),indent=2,sort_keys=True)+'\n');tmp.replace(args.out)

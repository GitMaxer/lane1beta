"""M432: local rich synaptic bridge learned from actual FIT branch-drive effects.
New extra contacts only; stock neural weights/decoder untouched. Teacher
sensory source/target pair is used on FIT/CAL only to estimate physical
branch-drive delta, not output logits. Frozen bridge is tested on disjoint
external learned edits with fixed sensory cue. Held target cue is privileged
offline teacher only; same-dose wrong/permuted controls retained.
"""
from __future__ import annotations
import argparse,json,random,hashlib,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from .benchmark_leaf_native_intervention import prepare,H
from .benchmark_leaf_rich_dendrite import align
from .ordered_leaf_operator import bind_predicted_leaves
from .ordered_harmonic_binding import encode
from .benchmark_hmt2_held_morphology import candidate_pairs,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .materialize_native_candidate import runtime_digest

def fit_pairs(enc,obs,assets,seed):
    seen={r.source:r for r in obs};out={}
    for name,src,limit in [('fit','train',16),('cal','dev',8)]:
        data=[]
        for role,l,x,y in candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{src}.conllu',enc,src):
            k=H(f'{name}:{role}:{x}:{y}')
            if k in seen:data.append((seen[k],x,y))
        data.sort(key=lambda q:H(f'{seed}:{q[0].source}'));assert len(data)>=limit;out[name]=data[:limit]
    return out

def field(enc,u,v):
    bins=bind_predicted_leaves(enc,(u,v));x,y=encode(bins,16);z=(y-x).ravel();n=np.linalg.norm(z)
    if n<=1e-12:raise ValueError('zero source difference')
    return z/n,bins[1]

from .calibrated_branch_bridge import ridge_bridge

def run(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        enc=core.vsa_encoder;owner,obs,accepted,chosen=prepare(enc,seed,assets)
        if not chosen:return dict(seed=seed,eligible=0,cases=[],test_ticks=0,warm_ticks=0)
        fitting=fit_pairs(enc,obs,assets,seed);ids={i for _,_,x,y,*_ in chosen for i in(x,y)};ids.update(map(int,rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),64-len(ids),replace=False)));ids=tuple(sorted(ids));loop=core.spiking_language_loop;loop.ensure_tokens(ids)
        core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;loop.learning_enabled=False;core.moe_cortex.capture_zone_afferents=True;vocab=tuple(loop.token_ids);assert len(vocab)==64
        wp=pin(loop.w_projector);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);cues={i:core.compute_stimulus_vec64([i]).detach().float().clone()for i in set(ids)|{j for rows in fitting.values()for _,x,y in rows for j in(x,y)}}
        warm=0
        for i in ids:warm+=int(core._single_tick_cortical_step(cues[i],hippocampal_learning_override=False).zone_spikes.sum())
        anchor=capture_native_checkpoint(core);stock=np.stack([c.dendrite.w_syn.detach().cpu().numpy().copy()for c in core.moe_cortex.columns]);physical_fit_ticks=0
        def actual_aff(tid):
            nonlocal physical_fit_ticks
            assert capture_native_checkpoint(core)==anchor
            with core.evaluation_context(strict_content=True):
                out=core._single_tick_cortical_step(cues[tid],hippocampal_learning_override=False);f=out.zone_event_frames[0];assert f.zone_afferents is not None;a=f.zone_afferents[:,0].detach().cpu().numpy().copy();physical_fit_ticks+=1
            assert capture_native_checkpoint(core)==anchor;return a
        panels={}
        for name,rows in fitting.items():
            X=[];Y=[]
            for r,x,y in rows:
                z,_=field(enc,r.before,r.after);a=actual_aff(x);b=actual_aff(y);X.append(np.linalg.norm(a,axis=-1)[:,None]*z[None,:]*.5);Y.append(np.einsum('zd,zkd->zk',b-a,stock))
            panels[name]=(np.stack(X),np.stack(Y));print('physical',seed,name,len(X),flush=True)
        alignment=align(core,seed);W0=np.stack([c.dendrite.w_syn[:,64:].detach().cpu().numpy().copy()for c in core.moe_cortex.columns]);masks=np.stack([c.dendrite.mask[64:].detach().cpu().numpy().copy()for c in core.moe_cortex.columns]);W,qualification=ridge_bridge(*panels['fit'],*panels['cal'],W0,masks)
        for i,c in enumerate(core.moe_cortex.columns):c.dendrite.w_syn[:,64:]=torch.from_numpy(W[i]).to(c.dendrite.w_syn);assert np.array_equal(c.dendrite.w_syn[:,:64].detach().cpu().numpy(),stock[i]);assert abs(float(torch.linalg.vector_norm(c.dendrite.w_syn[:,64:]))-np.linalg.norm(W0[i]))<1e-5
        frozen=[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns];case_results=[];ticks=0
        for source,role,x,y,u,receipt,source_bins,target_bins in chosen:
            assert owner.verify(receipt,u,expected_owner=owner.owner);learned,pred=field(enc,u,receipt.output);wrong=next((v for v in accepted if v[2]!=x and v[5].output!=receipt.output),None)
            if wrong is None:continue
            wrong_field,_=field(enc,u,wrong[5].output);fields={'zero':np.zeros_like(learned),'learned':learned,'wrong_object':wrong_field,'permuted':learned[rng.permutation(len(learned))],'teacher':np.zeros_like(learned)};anchor=capture_native_checkpoint(core);traj={};dose={}
            for name,z in fields.items():
                assert capture_native_checkpoint(core)==anchor;cue=cues[y if name=='teacher'else x].clone()
                with core.evaluation_context(strict_content=True):
                    for c in core.moe_cortex.columns:c.dendrite.set_rich(torch.as_tensor(z,dtype=c.dendrite.rich.dtype),absent=name in('zero','teacher'))
                    frames=[];branch=[]
                    for _ in range(12):
                        out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False);frames+=list(out.zone_event_frames);branch.append(np.concatenate([c.dendrite.branch_v.detach().cpu().numpy().ravel().copy()for c in core.moe_cortex.columns]))
                    loop=core.spiking_language_loop;life=core._require_life()
                    def step(z):
                        assert torch.equal(z,cue);out=life.present(core,z,plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False,token_event_at_start=True)
                        if getattr(loop,'requires_language_onset',False):out.language_onset=True
                        return out
                    with without_prediction_credit(loop):scores,out=loop.step(cue.clone(),vocab,learn=False,cortical_step=step)
                    frames+=list(out.zone_event_frames);assert len(frames)==12+life.cfg.ticks_per_token;ticks+=len(frames);branch.append(np.concatenate([c.dendrite.branch_v.detach().cpu().numpy().ravel().copy()for c in core.moe_cortex.columns]));d=0.
                    for f in frames:
                        if f.zone_afferents is None:raise ValueError('actual afferent source required')
                        d+=float(f.zone_afferents.detach().float().square().sum())*.25
                    dose[name]=d if name not in('zero','teacher')else 0.;traj[name]=(np.stack([f.spikes_by_zone.detach().cpu().numpy().copy()for f in frames]),np.stack([f.mesh_activity.detach().cpu().numpy().copy()for f in frames]),np.stack(branch),np.stack([f.router_input.detach().cpu().numpy().copy()for f in frames]),scores.detach().cpu().numpy().copy())
                assert capture_native_checkpoint(core)==anchor;assert frozen==[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns]
            metrics={};teacher=traj['teacher'];base=traj['zero'];q=vocab.index(y)
            for name,val in traj.items():
                if name!='teacher':assert np.array_equal(val[3][0],base[3][0]);score=val[-1];metrics[name]=dict(teacher_spike_mse=float(np.mean((val[0]-teacher[0])**2)),teacher_mesh_mse=float(np.mean((val[1]-teacher[1])**2)),teacher_branch_mse=float(np.mean((val[2]-teacher[2])**2)),baseline_spike_mse=float(np.mean((val[0]-base[0])**2)),baseline_mesh_mse=float(np.mean((val[1]-base[1])**2)),baseline_branch_mse=float(np.mean((val[2]-base[2])**2)),margin=float(score[q]-np.max(np.delete(score,q))),rank=int(np.count_nonzero(score>score[q])+1),dose=dose[name])
            row=dict(source=source,source_id=x,target_id=y,teacher_address_exact=bool(np.array_equal(pred,target_bins)),metrics=metrics,rollback_exact=True);case_results.append(row);print('held',seed,source,qualification['selected_lambda'],{k:(v['teacher_branch_mse'],v['teacher_spike_mse'],v['rank'])for k,v in metrics.items()},flush=True)
        assert wp==pin(core.spiking_language_loop.w_projector)and theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        return dict(seed=seed,eligible=len(accepted),cases=case_results,fit_ticks=physical_fit_ticks,test_ticks=ticks,warm_ticks=64,warm_spikes=warm,qualification=qualification,stock_weights_fixed=True,registered_vocabulary=64)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();assets=args.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1);out=[]
    cand=runtime_digest(Path.cwd());assert cand==('aa37a9372d16966dd6f114901c7e9ffd789dd16ac79966ee1d04a58a5bbb84ed',239)
    for seed in (432101,432111,432121):
        r=run(seed,assets);out.append(r);print('panel done',seed,len(r['cases']),flush=True);tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(complete=len(out)==3,scope='isolated unqualified 239-file current HMT3+rich physical bridge; FIT actual teacher branch drive only, CAL qualification, held actual cue fixed and oracle teacher comparison, no deployment',runtime=list(cand),panels=out),indent=2,sort_keys=True)+'\n');tmp.replace(args.out)

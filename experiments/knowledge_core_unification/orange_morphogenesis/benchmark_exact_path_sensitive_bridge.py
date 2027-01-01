"""M457: exact-call local somatic-path-weighted receiver native factorial.
The physical FIT/CAL responses define a measured, target-free local
dendrite Jacobian with exact observed zero response. The resulting detached
receiver is compared to the same analytic prior and wrong-field control
on new disjoint physical owner cases. No readout training or native default.
"""
from __future__ import annotations
import argparse,json,random,hashlib,time
from copy import deepcopy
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

from .somatic_sensitivity_bridge import fit_somatic_receiver
from .exact_native_branch_sensitivity import observe_dendrite_calls,exact_local_response

def run(seed,assets,full_vocab=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        enc=core.vsa_encoder;owner,obs,accepted,chosen=prepare(enc,seed,assets)
        if not chosen:return dict(seed=seed,eligible=0,cases=[],test_ticks=0,warm_ticks=0)
        fitting=fit_pairs(enc,obs,assets,seed);ids={i for _,_,x,y,*_ in chosen for i in(x,y)};ids.update(map(int,rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),64-len(ids),replace=False)));ids=tuple(sorted(ids));loop=core.spiking_language_loop;loop.ensure_tokens(tuple(range(enc.vocab_size)) if full_vocab else ids)
        core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;loop.learning_enabled=False;core.moe_cortex.capture_zone_afferents=True;vocab=tuple(loop.token_ids);assert len(vocab)==(enc.vocab_size if full_vocab else 64)
        wp=pin(loop.w_projector);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);cues={i:core.compute_stimulus_vec64([i]).detach().float().clone()for i in set(ids)|{j for rows in fitting.values()for _,x,y in rows for j in(x,y)}}
        warm=0
        for i in ids:warm+=int(core._single_tick_cortical_step(cues[i],hippocampal_learning_override=False).zone_spikes.sum())
        anchor=capture_native_checkpoint(core);stock=np.stack([c.dendrite.w_syn.detach().cpu().numpy().copy()for c in core.moe_cortex.columns]);physical_fit_ticks=0
        plateau_changes=0
        def actual_aff(tid, jacobian):
            nonlocal physical_fit_ticks,plateau_changes
            assert capture_native_checkpoint(core)==anchor
            with core.evaluation_context(strict_content=True):
                with observe_dendrite_calls(core.moe_cortex.columns) as observed:
                    out=core._single_tick_cortical_step(cues[tid],hippocampal_learning_override=False);f=out.zone_event_frames[0]
                nzone=len(core.moe_cortex.columns)
                assert f.zone_afferents is not None
                if set(f.active_zone_ids)!=set(range(nzone)) or set(observed)!=set(range(nzone)):raise ValueError('each fitted zone requires an actual call witness')
                aff=f.zone_afferents[:,0].detach().cpu().clone();physical_fit_ticks+=1
                resp=[];jac=[]
                for idx in range(nzone):
                    call=observed[idx]
                    assert torch.equal(call[1].detach().cpu().reshape(-1),aff[idx].reshape(-1))
                    g,J,n=exact_local_response(call,jacobian=jacobian)
                    resp.append(g);jac.append(J);plateau_changes+=n
            assert capture_native_checkpoint(core)==anchor
            return aff.numpy(),np.stack(resp),np.stack(jac) if jacobian else None
        panels={}
        for name,rows in fitting.items():
            X=[];J=[];Y=[]
            for r,x,y in rows:
                z,_=field(enc,r.before,r.after);a,ga,ja=actual_aff(x,True);b,gb,_=actual_aff(y,False)
                X.append(np.linalg.norm(a,axis=-1)[:,None]*z[None,:]*.5);J.append(ja);Y.append(gb-ga)
            panels[name]=(np.stack(X),np.stack(J),np.stack(Y));print('physical',seed,name,len(X),flush=True)
        alignment=align(core,seed);W0=np.stack([c.dendrite.w_syn[:,64:].detach().cpu().numpy().copy()for c in core.moe_cortex.columns]);masks=np.stack([c.dendrite.mask[64:].detach().cpu().numpy().copy()for c in core.moe_cortex.columns])
        W,qualification=fit_somatic_receiver(*panels['fit'],*panels['cal'],W0,masks)
        qualification['local_plateau_difference_count']=plateau_changes
        def install(receiver):
            for i,c in enumerate(core.moe_cortex.columns):
                c.dendrite.w_syn[:,64:]=torch.from_numpy(receiver[i]).to(c.dendrite.w_syn)
                assert np.array_equal(c.dendrite.w_syn[:,:64].detach().cpu().numpy(),stock[i])
                assert abs(float(torch.linalg.vector_norm(c.dendrite.w_syn[:,64:]))-np.linalg.norm(W0[i]))<1e-5
                assert np.array_equal(c.dendrite.mask[64:].detach().cpu().numpy(),masks[i])
        install(W0);common=capture_native_checkpoint(core);case_results=[];ticks=0
        for source,role,x,y,u,receipt,source_bins,target_bins in chosen:
            assert owner.verify(receipt,u,expected_owner=owner.owner)
            learned,pred=field(enc,u,receipt.output)
            wrong=next((v for v in accepted if v[2]!=x and v[5].output!=receipt.output and v[4]!=u),None)
            if wrong is None:continue
            assert owner.verify(wrong[5],wrong[4],expected_owner=owner.owner)
            assert not owner.verify(wrong[5],u,expected_owner=owner.owner)
            wrong_field,_=field(enc,u,wrong[5].output)
            controls={'zero':np.zeros_like(learned),'true':learned,'wrong':wrong_field,'perm':learned[rng.permutation(len(learned))],'teacher':np.zeros_like(learned)}
            assert all(abs(np.linalg.norm(z)-1)<1e-12 for name,z in controls.items() if name not in ('zero','teacher'))
            traj={};dose={};dwell={};case_order=list(rng.permutation(('analytic','fitted')))
            for recv in case_order:
                assert capture_native_checkpoint(core)==common
                install(W0 if recv=='analytic' else W)
                anchor=capture_native_checkpoint(core)
                frozen=[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns]
                for name in rng.permutation(tuple(controls)):
                    z=controls[name]
                    assert capture_native_checkpoint(core)==anchor
                    cue=cues[y if name=='teacher' else x].clone()
                    with core.evaluation_context(strict_content=True):
                        for c in core.moe_cortex.columns:c.dendrite.set_rich(torch.as_tensor(z,dtype=c.dendrite.rich.dtype),absent=name in('zero','teacher'))
                        frames=[];branch=[]
                        for _ in range(12):
                            out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False);frames+=list(out.zone_event_frames);branch.append(np.concatenate([c.dendrite.branch_v.detach().cpu().numpy().ravel().copy()for c in core.moe_cortex.columns]))
                        life=core._require_life()
                        def step(z):
                            assert torch.equal(z,cue)
                            out=life.present(core,z,plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False,capture_refractory_dwell=True,stop_on_zonal_event=False,token_event_at_start=True)
                            if getattr(loop,'requires_language_onset',False):out.language_onset=True
                            return out
                        with without_prediction_credit(loop):scores,out=loop.step(cue.clone(),vocab,learn=False,cortical_step=step)
                        frames+=list(out.zone_event_frames);assert len(frames)==12+life.cfg.ticks_per_token;ticks+=len(frames)
                        branch.append(np.concatenate([c.dendrite.branch_v.detach().cpu().numpy().ravel().copy()for c in core.moe_cortex.columns]))
                        d=0.
                        for f in frames:
                            if f.zone_afferents is None:raise ValueError('actual afferent source required')
                            d+=float(f.zone_afferents[:,0].detach().float().square().sum())*.25
                        key=recv+'_'+name
                        dwell_rows=[row for f in out.zone_event_frames for row in (f.refractory_dwell_by_zone or {}).values() if row is not None]
                        if not dwell_rows or any(row['valid'] is not True for row in dwell_rows):raise ValueError('actual native refractory evidence required')
                        dwell[key]={k:sum(row[k] for row in dwell_rows) for k in ('supra_count','refractory_blocked_supra_count','metabolic_blocked_supra_count','emitted_supra_count','qualifying_count')}
                        dose[key]=d if name not in('zero','teacher')else 0.
                        traj[key]=(np.stack([f.spikes_by_zone.detach().cpu().numpy().copy()for f in frames]),np.stack([f.mesh_activity.detach().cpu().numpy().copy()for f in frames]),np.stack(branch),np.stack([f.router_input.detach().cpu().numpy().copy()for f in frames]),np.stack([f.mesh_final_source.detach().cpu().numpy().copy()for f in frames]),scores.detach().cpu().numpy().copy())
                    assert capture_native_checkpoint(core)==anchor
                    assert frozen==[(pin(c.dendrite.w_syn),pin(c.dendrite.mask))for c in core.moe_cortex.columns]
                install(W0)
                assert capture_native_checkpoint(core)==common
            for name in ('zero','teacher'):
                assert all(np.array_equal(a,b) for a,b in zip(traj['analytic_'+name],traj['fitted_'+name]))
            metrics={};teacher=traj['analytic_teacher'];base=traj['analytic_zero'];q=vocab.index(y)
            for name,val in traj.items():
                if not name.endswith('_teacher'):assert np.array_equal(val[3][0],base[3][0])
                score=val[-1];metrics[name]=dict(teacher_spike_mse=float(np.mean((val[0]-teacher[0])**2)),teacher_mesh_mse=float(np.mean((val[1]-teacher[1])**2)),teacher_branch_mse=float(np.mean((val[2]-teacher[2])**2)),baseline_spike_mse=float(np.mean((val[0]-base[0])**2)),baseline_mesh_mse=float(np.mean((val[1]-base[1])**2)),baseline_branch_mse=float(np.mean((val[2]-base[2])**2)),raw_spikes=int(val[0].sum()),new_raw_spikes=int(np.count_nonzero((val[0]>0)&(base[0]==0))),source_change=int(np.count_nonzero(val[4]!=base[4])),margin=float(score[q]-np.max(np.delete(score,q))),rank=int(np.count_nonzero(score>score[q])+1),tie_count=int(np.count_nonzero(score==score[q])),dose=dose[name],decision_dwell=dwell[name])
            interaction={}
            for metric in ('teacher_spike_mse','teacher_mesh_mse','teacher_branch_mse','margin'):
                sign=1 if metric=='margin' else -1
                gain=sign*(metrics['fitted_true'][metric]-metrics['analytic_true'][metric])
                wrong_gain=sign*(metrics['fitted_wrong'][metric]-metrics['analytic_wrong'][metric])
                interaction[metric]={'true_gain':gain,'wrong_gain':wrong_gain,'interaction':gain-wrong_gain}
            row=dict(source=source,source_id=x,target_id=y,teacher_address_exact=bool(np.array_equal(pred,target_bins)),metrics=metrics,interaction=interaction,rollback_exact=True,common_zero_teacher_exact=True,wrong_source_verified=True,receiver_order=case_order)
            case_results.append(row)
            print('held',seed,source,qualification['selected_lambda'],interaction,flush=True)
        assert wp==pin(core.spiking_language_loop.w_projector)and theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        return dict(seed=seed,eligible=len(accepted),cases=case_results,fit_ticks=physical_fit_ticks,test_ticks=ticks,warm_ticks=64,warm_spikes=warm,qualification=qualification,stock_weights_fixed=True,registered_vocabulary=len(vocab))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--full-vocab',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[453111,453121]);args=p.parse_args();assets=args.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1);out=[]
    cand=runtime_digest(Path.cwd());assert cand==('c4b1e3414ca9cfa224611a7b18c2e7c21ef0496fdb8770242acd616d01bc3107',247)
    for seed in args.seeds:
        r=run(seed,assets,args.full_vocab);out.append(r);print('panel done',seed,len(r['cases']),flush=True);tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(complete=len(out)==len(args.seeds),scope='isolated unqualified 247-file HMT7+rich receiver; analytic versus exact-call somatic-path fitted crossed with true/wrong/perm/zero/teacher, fixed raw cue; no deployment',runtime=list(cand),panels=out),indent=2,sort_keys=True)+'\n');tmp.replace(args.out)

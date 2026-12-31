"""M296 group-trained HKB magnitude-coded local branch calibration.
True observed physical residual teacher, actor-crossfit source forecasts,
CAL-only bounded ridge/gain local inverse. Compare untrained, SGD, physically
wrong actor and Gram-rotated trained shams, exact native held physics.
No language label/output changes, stock64 protected. Candidate only.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .grouped_derived_field import GroupedDerivedField
from .source_magnitude_policy import SourceMagnitudePolicy
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from .protected_branch_solve import inverse_voltage
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,rs,X,Y,B,G,C):
    owner,mapping,prior,target,fit,cal,he,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C);fi=np.asarray([i for a in fit for i in a]);ca=np.asarray([i for a in cal for i in a]);rng=np.random.default_rng(seed+296031);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced')
    def select(ix,n,cap):
        counts={};out=[]
        for i in rng.permutation(ix):
            if counts.get(G[i],0)>=cap:continue
            counts[G[i]]=counts.get(G[i],0)+1;out.append(i)
            if len(out)>=n:break
        return out
    train=select(fi,48,2);cal=select(ca,20,2);held=select(he,5,1)
    if len(train)<24 or len(cal)<8 or len(held)<4:return dict(seed=seed,qualified=False)
    full=GroupedDerivedField(owner,receipts,**qual);policy=SourceMagnitudePolicy(owner,full,expected_generation=owner.digest());forecast=np.zeros((len(Y),256));truth=(target-prior)@P.T
    for group in sorted(set(G[train])):
        model=GroupedDerivedField(owner,tuple(mapping[i] for i in np.r_[fi,ca] if G[i]!=group),**qual);ids=np.asarray([i for i in train if G[i]==group]);forecast[ids]=(model.predict(owner,prior[ids],expected_generation=owner.digest())-prior[ids])@P.T
    idx=np.asarray(cal+held);forecast[idx]=(full.predict(owner,prior[idx],expected_generation=owner.digest())-prior[idx])@P.T
    sham=np.zeros_like(forecast)
    for subset in (train,cal,held):
        for j,i in enumerate(subset):
            wrong=next(subset[(j+k)%len(subset)] for k in range(1,len(subset)) if G[subset[(j+k)%len(subset)]]!=G[i]);sham[i]=forecast[wrong]*np.linalg.norm(forecast[i])/max(np.linalg.norm(forecast[wrong]),1e-12)
    perm=rng.permutation(256);sign=rng.choice((-1.,1.),size=256);rot=forecast[:,perm]*sign;assert np.max(abs(forecast[train]@forecast[train].T-rot[train]@rot[train].T))<1e-10
    bound=policy.bound
    def amplitude(v):return max(1e-8,2.*min(float(np.linalg.norm(v))/max(bound,1e-12),1.))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone()
    c0=cue.detach().cpu().numpy()
    def raw(v):
        n=float(np.linalg.norm(v));return torch.from_numpy(np.concatenate((c0,amplitude(v)*v/max(n,1e-12)*np.linalg.norm(c0))).astype(np.float32))[None,:]
    modes={'untrained':forecast,'sgd':forecast,'learned':forecast,'mispair_learned':sham,'rotated_learned':rot,'teacher':truth}
    states={k:[] for k in modes};local_calls=0;local_updates={k:0 for k in modes};local_overlap={};solve_info={}
    def inverse_fit(tree,xs,targets,cs,ct):
        before=tree.w_syn.clone();a=torch.cat(xs).double();y=torch.cat(targets).double()
        desired,clipped=inverse_voltage(tree,y);mask=(torch.arange(tree.k)[:,None]==tree.mask[None,:]).double()
        residual=desired-a@(before.double()*mask).T
        def objective():return float(np.mean([float((measured_voltage(tree,q)-t).square().mean()) for q,t in zip(cs,ct)]))
        baseline=objective();best=(baseline,0.,0.,before.clone());evals=len(cs);rejected=0
        for ridge in (.01,.1,1.,10.,100.):
            direction=torch.zeros_like(before,dtype=torch.float64)
            for k in range(tree.k):
                ix=torch.nonzero(tree.mask[64:]==k).flatten()+64;x=a[:,ix]
                if not x.numel():continue
                coef=torch.linalg.solve(x@x.T+ridge*torch.eye(len(a),dtype=x.dtype),residual[:,k]);direction[k,ix]=x.T@coef
            for gain in (.125,.25,.5,1.):
                cand=(before.double()+gain*direction).to(before)
                if not bool(torch.isfinite(cand).all()) or not bool((cand.abs()<=3.).all()):rejected+=1;continue
                tree.w_syn=cand;score=objective();evals+=len(cs)
                if score<best[0]:best=(score,ridge,gain,cand.clone())
        tree.w_syn=best[3];assert torch.equal(tree.w_syn[:,:64],before[:,:64])
        return dict(cal_before=baseline,cal_after=best[0],ridge=best[1],gain=best[2],clipped_targets=clipped,local_evals=evals,rejected=rejected,changed_weights=int(torch.count_nonzero(tree.w_syn!=before)))
    for col,d in enumerate(stock):
        init=expanded(d,256,seed+296131+col);teacher=deepcopy(init)
        wanted=[measured_voltage(teacher,raw(truth[i])) for i in train];validation=[measured_voltage(teacher,raw(truth[i])) for i in cal];target_held=[measured_voltage(teacher,raw(truth[i])) for i in held]
        local_calls+=len(train)+len(cal)+len(held)
        for k,F in modes.items():
            learner=deepcopy(init)
            if k=='sgd':
                x=[raw(F[i]) for i in train]
                for epoch in range(12):
                    for z,t in zip(x,wanted):train_branch(learner,z,t,eta=.02);local_updates[k]+=1;local_calls+=1
            elif k!='untrained' and k!='teacher':
                answer=inverse_fit(learner,[raw(F[i]) for i in train],wanted,[raw(F[i]) for i in cal],validation)
                solve_info.setdefault(k,[]).append(answer);local_calls+=answer['local_evals'];local_updates[k]+=answer['changed_weights']
            errs=[float((measured_voltage(learner,raw(F[i]))-t).square().mean()) for i,t in zip(held,target_held)]
            local_calls+=len(held);local_overlap.setdefault(k,[]).extend(errs)
            assert torch.equal(learner.w_syn[:,:64],d.w_syn) and torch.equal(learner.alpha,d.alpha)
            states[k].append((learner.mask.clone(),learner.w_syn.clone()))
    warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();base=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    ticks=0
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    def install(k):
        for j,c in enumerate(columns):
            d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+296131+j,gain=1.)
            mask,weights=states[k][j];d.mask=mask.clone();d.w_syn=weights.clone();d._branch_mask_cache=None;d._branch_mask_key=None;d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    def rich(v):
        n=np.linalg.norm(v);fixed=theta()
        for c in columns:
            d=c.dendrite;d.set_rich(torch.as_tensor(v,dtype=d.rich.dtype,device=d.rich.device),absent=n<=1e-12);d.gain=amplitude(v)
        assert theta()==fixed
    def collect(n):
        nonlocal ticks
        fixed=theta();s=[];r=[];v=[]
        for _ in range(n):
            out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            s.append(out.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());r.append(out.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        ticks+=n;assert theta()==fixed
        return tuple(np.stack(t) for t in (s,r,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metric(x,t):return dict(branch_mse=float(np.mean((x[2]-t[2])**2)),mesh_mse=float(np.mean((x[1]-t[1])**2)),spike_hamming=float(np.mean(x[0]!=t[0])))
    cases=[]
    try:
        # All zero-rich prefixes are physically identical despite the
        # different extra-coordinate weights, since stock64 is protected.
        restore();install('teacher');prefix=collect(16)
        for i in held:
            outputs={}
            for k,F in modes.items():
                restore();install(k);assert same(collect(16),prefix)
                imgs=[physical_image(c.dendrite) for c in columns];rich(F[i]);assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(imgs,columns));outputs[k]=collect(32)
            restore();install('learned');assert same(collect(16),prefix);rich(np.zeros(256));outputs['zero']=collect(32)
            restore();install('learned');assert same(collect(16),prefix);rich(forecast[i]);assert same(collect(32),outputs['learned'])
            vals={k:metric(tr,outputs['teacher']) for k,tr in outputs.items() if k!='teacher'}
            cases.append(dict(metrics=vals,actual_vs_zero=not np.array_equal(outputs['learned'][0],outputs['zero'][0]),teacher_vs_zero=not np.array_equal(outputs['teacher'][0],outputs['zero'][0]),exact_reference=True))
            print(seed,len(cases),{k:v['branch_mse'] for k,v in vals.items()},flush=True)
        return dict(seed=seed,qualified=True,train=len(train),cal=len(cal),held=len(held),solve_info=solve_info,local_updates=local_updates,local_branch_calls=local_calls,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,local_held_voltage={k:float(np.mean(v)) for k,v in local_overlap.items()},cases=cases,rollback_exact=True,source_receipts=len(receipts),fit_groups=full.fit_groups,scale_bound=bound)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(296101,296111,296121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,rs,X,Y,B,G,C);results.append(r)
        finally:core.close()
        result=dict(scope='actual grouped HKB actor-crossfit magnitude-coded source residual, observed future physical local teacher, analytic ridge vs SGD and wrong/Gram rotation matched shams, exact native held; no output training',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)

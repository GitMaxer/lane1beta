"""M249 actual same-tick branch-state source evidence, with genuine
final transmitting cell mass. Compare against source mass/soma/address
trace and detached unqualified branch-average diagnostic upper bound.
Prospective full47 and aligned14 input; no raw M features or native logits.
FIT-only numerical observability gate. Actor held labels only probe audit.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_prospective_field_probe import source_fields,select_panels
from .local_dendritic_intervention import pin
from .observable_feature_probe import fit_observable
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from .source_branch_observation import source_branch_observation
from .physical_branch_chart import PhysicalBranchChart
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,X,Y,B,G):
    m=source_fields(seed,X,Y,B,G);fi,he=m['fi'],m['he'];train=select_panels(seed+23900,Y,G,fi,12);test=select_panels(seed+23901,Y,G,he,4)
    if len(train)<12 or len(test)<4:return dict(seed=seed,qualified=False)
    rng=np.random.default_rng(seed+243000);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced')
    chart=PhysicalBranchChart(seed+225031);fields={'static':m['pred']@P.T,'aligned14':(m['pred']@m['bases']['reliable'])@chart.embedding.T};bound=float(np.quantile(np.linalg.norm(fields['static'][fi],axis=1),.9));T=np.sign(Y[np.r_[train,test],-1]);g=G[train]
    projection=rng.choice((-1.,1.),size=(4*2*128,128))/np.sqrt(128)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    cue=core.compute_stimulus_vec64(core.encode_text('What will be the direction of rotation?')).detach().clone()
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    def collect(v,mode,cap=True):
        restore();cls=FrozenSourceAfferent
        amp=1.5*min(float(np.linalg.norm(v))/max(bound,1e-12),1.);amp=max(1e-8,amp)
        for k,c in enumerate(columns):
            d=cls(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+243031+k,gain=amp)
            if mode=='aligned14':chart.configure(d,k,norm=1.25)
            d.set_rich(torch.as_tensor(v,dtype=d.rich.dtype),absent=float(np.linalg.norm(v))<=1e-12);c.dendrite=d
        fixed=[pin(c.dendrite.w_syn) for c in columns];core.moe_cortex.capture_zone_afferents=True;core.moe_cortex.capture_cell_contacts=cap
        mass=[];soma=[];address=[];branch=[];unqualified=[];energy=0.;frames=0
        for _ in range(32):
            out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False);f=out.zone_event_frames[0]
            sp=f.spikes_by_zone[:,0].detach().float().cpu().numpy();src=f.mesh_final_source[0].detach().cpu().numpy();a=f.mesh_activity[0].detach().float().cpu().numpy();ff=f.zone_afferents[:,0].detach().float().cpu().numpy()
            soma.append(sp.copy());address.append(np.stack([a*(src==j) for j in range(2)]))
            if cap:
                ms=f.cell_source_mass.detach().float().cpu().numpy();assert np.all(ms[sp<=0]==0);np.testing.assert_allclose(ms.sum(1),address[-1].sum(1),atol=2e-6,rtol=2e-5);mass.append(ms.copy());frames+=int(ms.sum()>0)
                branch.append(source_branch_observation(f,columns,core.moe_cortex.column_last_active_tick,int(core.moe_cortex.global_clock_tick)))
                # Diagnostic upper bound only: subthreshold/unqualified
                # average is not transport via source event and never used
                # as valid evidence.
                free=np.zeros((2,14),dtype=np.float32)
                for j in f.active_zone_ids:
                    d=columns[j].dendrite;free[j,:7]=((d.branch_v[0]+70.)/60.).mean(0).detach().cpu().numpy();free[j,7:]=(d.plateau[0]>0).float().mean(0).detach().cpu().numpy()
                unqualified.append(free)
            for k,c in enumerate(columns):
                d=c.dendrite;norm=float(np.linalg.norm(ff[k]))
                energy+=(d.gain*norm)**2*float(d.rich.square().sum())
        assert fixed==[pin(c.dendrite.w_syn) for c in columns]
        return dict(mass=np.stack(mass) if cap else None,branch=np.stack(branch) if cap else None,unqualified=np.stack(unqualified) if cap else None,soma=np.stack(soma),address=np.stack(address),energy=energy,source_frames=frames)
    def norm(a):
        n=np.linalg.norm(a);return a/n if n>1e-5 else np.zeros_like(a)
    def features(r):
        out={}
        for name,z in [('mass',r['mass']),('soma',r['soma']),('address',r['address'])]:
            chunks=np.stack([q.sum(0) for q in np.array_split(z,4)])
            out[name+'_temporal']=norm(chunks.reshape(-1)@projection)
            q=np.zeros_like(chunks);q[0]=z.sum(0);out[name+'_pooled']=norm(q.reshape(-1)@projection)
            out[name+'_counts']=norm(chunks.sum(2).ravel())
        for name,z in [('branch_source',r['branch']),('branch_unqualified',r['unqualified'])]:
            chunks=np.stack([q.sum(0) for q in np.array_split(z,4)])
            # 112 exact physical coordinates, pad to same 128D budget.
            a=chunks.reshape(-1);out[name+'_temporal']=norm(np.pad(a,(0,128-len(a))))
            q=np.zeros_like(chunks);q[0]=z.sum(0);a=q.reshape(-1);out[name+'_pooled']=norm(np.pad(a,(0,128-len(a))))
        return out
    def probe(F,actual_labels,lam=.01):
        x=np.column_stack((F,np.ones(len(F))));return x.T@np.linalg.solve(x@x.T+lam*np.eye(len(F)),actual_labels)
    def apply(W,F):return np.column_stack((F,np.ones(len(F))))@W
    order=np.argsort(g,kind='stable');shift=int(max(np.unique(g,return_counts=True)[1]));assert shift*2<=len(g);mis=np.empty(len(g),dtype=int);mis[order]=np.roll(order,shift)
    out={}
    try:
        # Capture parity from a real physical trajectory; verify same
        # input weights and physiology from the canonical stock snapshot.
        a=collect(fields['static'][train[0]],'static',False);b=collect(fields['static'][train[0]],'static',True)
        assert np.array_equal(a['soma'],b['soma']) and np.array_equal(a['address'],b['address'])
        for mode in ('static','aligned14'):
            zero=collect(np.zeros(256),mode);r=[collect(fields[mode][i],mode) for i in np.r_[train,test]];xs=[features(z) for z in r];z=features(zero);n=len(train);metrics={}
            for name in xs[0]:
                F=np.stack([a[name] for a in xs]);valid=np.linalg.norm(F,axis=1)>1e-10;hits=0;cv=[];gcv=0;gcoverage=0
                for person in sorted(set(g)):
                    keep=(g!=person)&valid[:n];audit=(g==person)&valid[:n]
                    if keep.any() and audit.any():
                        p=apply(probe(F[:n][keep],T[:n][keep]),F[:n][audit]);hits+=int((np.sign(p)==T[:n][audit]).sum());cv.extend((p*T[:n][audit]).tolist())
                        q=fit_observable(F[:n][keep],T[:n][keep]);pred,_,qualified=q.predict(F[:n][audit]);gcv+=int(((pred==T[:n][audit])&qualified).sum());gcoverage+=int(qualified.sum())
                if valid[:n].any():
                    p=apply(probe(F[:n][valid[:n]],T[:n][valid[:n]]),F[n:]);q=apply(probe(F[:n][valid[:n]],T[:n][mis][valid[:n]]),F[n:])
                else:p=q=np.zeros(len(test))
                obs=F[:n][valid[:n]];ss=np.linalg.svd(obs-obs.mean(0),compute_uv=False) if len(obs) else np.zeros(0)
                gated=fit_observable(F[:n],T[:n]);gp,_,ga=gated.predict(F[n:])
                sham_g=fit_observable(F[:n],T[:n][mis]);gs,_,gsa=sham_g.predict(F[n:])
                audit=dict(fit_cv_correct=gcv,fit_cv_coverage=gcoverage,held_correct=int(((gp==T[n:])&ga).sum()),held_coverage=int(ga.sum()),held_mispaired_correct=int(((gs==T[n:])&gsa).sum()),held_mispaired_coverage=int(gsa.sum()),rank=gated.basis.shape[1])
                metrics[name]=dict(gated=audit,fit_cv_correct=hits,fit_cv_margin=float(np.mean(cv)) if cv else 0.,held_correct=int(((np.sign(p)==T[n:])&valid[n:]).sum()),held_mispaired_correct=int(((np.sign(q)==T[n:])&valid[n:]).sum()),rank=int((ss>1e-5).sum()),available=int(valid.sum()),mean_delta_from_zero=float(np.mean(np.linalg.norm(F-z[name],axis=1))))
            selected=max((k for k in metrics if 'unqualified' not in k),key=lambda m:(metrics[m]['gated']['fit_cv_correct'],-metrics[m]['gated']['fit_cv_coverage'],metrics[m]['gated']['rank']))
            record=dict(selected_fit=selected,arms=metrics,mean_delivered_energy=float(np.mean([a['energy'] for a in r])),source_frames=sum(a['source_frames'] for a in r),mean_soma_delta_from_zero=float(np.mean([np.mean(a['soma']!=zero['soma']) for a in r])))
            out[mode]=record;print(seed,mode,record,flush=True)
        return dict(seed=seed,qualified=True,train=len(train),held=len(test),warm_spikes=warm,physical_ticks=(2*(len(train)+len(test)+1)+2)*32,arms=out,exact_capture_parity=True,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=217101);a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,X,Y,B,G)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual same-tick dendritic source-state trace of true final Mesh senders, compared with mass/soma/address and non-authoritative raw upper bound, prospective fields, detached actor CV, no decoder hook',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')

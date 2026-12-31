"""M260: physical source association control for branch observation.
Predeclare aligned14 and pooled true-sender branch trace using prior M249/M256.
Same input field norm and source actor split, compare actual predictor versus
source-mispaired predictor both trained on same observations and wrong held
source field, separate label-mismatch control. No native decoder.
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
        mode='aligned14';actual=fields[mode];bad=(m['sham']@m['bases']['reliable'])@chart.embedding.T
        bad=bad*np.linalg.norm(actual,axis=1,keepdims=True)/np.maximum(np.linalg.norm(bad,axis=1,keepdims=True),1e-12)
        idx=np.r_[train,test];n=len(train)
        # Second matched control: cyclically wrong held actor field, selected
        # without target sign; FIT and HELD partitions never mix.
        wrong_idx=np.r_[train[np.roll(np.arange(n),n//2)],test[np.roll(np.arange(len(test)),len(test)//2)]]
        # Ensure no same-actor mismatching; group counts in balanced panels may
        # repeat across signs, so deterministic find a valid rotation.
        def shift_index(ids):
            for k in range(1,len(ids)):
                z=np.roll(ids,k)
                if np.all(G[z]!=G[ids]):return z
            raise ValueError('no independent actor mispair')
        wrong_idx=np.r_[shift_index(train),shift_index(test)];wrong=actual[wrong_idx].copy();wrong*=np.linalg.norm(actual[idx],axis=1,keepdims=True)/np.maximum(np.linalg.norm(wrong,axis=1,keepdims=True),1e-12)
        arr={'actual':actual[idx],'mispaired_predictor':bad[idx],'wrong_actor':wrong};traces={};doses={}
        a=collect(actual[train[0]],mode,False);b=collect(actual[train[0]],mode,True);assert np.array_equal(a['soma'],b['soma']) and np.array_equal(a['address'],b['address'])
        zero=collect(np.zeros(256),mode)
        for name,A in arr.items():
            r=[collect(v,mode) for v in A];traces[name]=[features(z) for z in r];doses[name]=float(np.mean([z['energy'] for z in r]));print(seed,name,doses[name],flush=True)
        for key in ('branch_source_pooled','branch_source_temporal','mass_temporal','soma_temporal'):
            F={k:np.stack([z[key] for z in v]) for k,v in traces.items()};S={}
            for tr,A in F.items():
                fit=fit_observable(A[:n],T[:n]);ev={}
                for te,B in F.items():
                    y,_,ok=fit.predict(B[n:]);ev[te]=dict(correct=int(((y==T[n:])&ok).sum()),coverage=int(ok.sum()))
                S[tr]=dict(rank=fit.basis.shape[1],held=ev)
            # Wrong labels benchmark is separate from wrong physical source.
            q=fit_observable(F['actual'][:n],T[:n][mis]);y,_,ok=q.predict(F['actual'][n:]);S['wrong_labels']=dict(correct=int(((y==T[n:])&ok).sum()),coverage=int(ok.sum()))
            out[key]=S
        return dict(seed=seed,qualified=True,train=len(train),held=len(test),warm_spikes=warm,physical_ticks=(3*len(idx)+3)*32,arms=out,mean_delivered_dose=doses,exact_capture_parity=True,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=260101);a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,X,Y,B,G)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual true sender physical branch trace, matched source field norms, actual vs mispaired predictor vs wrong physical actor, no native decoder',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')

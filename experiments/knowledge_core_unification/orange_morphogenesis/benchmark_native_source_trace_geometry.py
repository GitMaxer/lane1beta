"""M236 multi-clock source-supported *physical* trace diagnostic.
Same trained native Flat and fixed cue, freeze all weights. Integrate
actual earlier soma and Mesh receipt frames across 4/16/32/64 real ticks,
instead of expecting a later one-token event to retain earlier evidence.
Only detached probes of observed trajectories; no runtime decoder edits.
Retrospective whole observed motion field; actor-disjoint validation.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows,physical
from .benchmark_kit_signed_operators import effect
from .local_dendritic_intervention import pin
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.cognition.language.cell_binding import bind_contacts,bind_voltage
from ziwago.cognition.language.speech_trace import source_clock_binding

def run(core,seed,rs):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(sorted({r['group'] for r in rs})));fit=set(groups[:int(.65*len(groups))]);fi=[i for i,r in enumerate(rs) if r['group'] in fit];he=[i for i,r in enumerate(rs) if r['group'] not in fit]
    Y=np.stack([effect(r) for r in rs])[:,2];X=np.stack([physical(r,0) for r in rs]);fm=X[fi].mean(0);fs=np.maximum(X[fi].std(0),.05);R=rng.choice((-1.,1.),size=(256,X.shape[1]))/np.sqrt(X.shape[1]);M=(X-fm)/fs@R.T
    def select(ids,sign,n):
        z=[i for i in ids if Y[i]*sign>=np.pi/2 and np.linalg.norm(M[i])>1e-12];rng.shuffle(z);chosen=[];people=set()
        for i in z:
            if rs[i]['group'] in people:continue
            chosen.append(i);people.add(rs[i]['group'])
            if len(chosen)>=n:break
        return chosen
    train=select(fi,-1,6)+select(fi,1,6);test=select(he,-1,4)+select(he,1,4)
    if len(train)<8 or not test:return dict(seed=seed,qualified=False,train=len(train),test=len(test))
    prompt='What is the direction of rotation?';s_ids=core.encode_text(prompt);cue=core.compute_stimulus_vec64(s_ids)
    responses={s:core.encode_text(t) for s,t in ((-1,'negative rotation'),(1,'positive rotation'))};target={s:v[0] for s,v in responses.items()}
    assert all(len(v)==2 for v in responses.values())
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.as_tensor(M[train[0]],dtype=c.dendrite.w_syn.dtype),seed=seed+214031+k,gain=2.);c.dendrite=d
    owners=[c.dendrite for c in columns]
    def theta():return [pin(c.dendrite.w_syn) for c in columns]
    fixed=theta();warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    # A legitimate native training phase builds the full learned vocabulary.
    # A fresh untrained organism has no valid decoder; never initialize its
    # readout directly. Match M216 staged content-before-completion.
    training=[]
    core.learning_enabled=True;core.life.learning_enabled=True;core.spiking_language_loop.learning_enabled=True
    for wave,final in enumerate((False,False,False,True,True),1):
        updates=events=0
        for i in rng.permutation(train):
            for c in columns:
                x=torch.as_tensor(M[i],dtype=c.dendrite.w_syn.dtype,device=c.dendrite.w_syn.device);c.dendrite.set_rich(x)
            report=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('KIT-observed-rotation',list(s_ids),list(responses[1 if Y[i]>0 else -1]),quality_reward_hint=2.8,is_final=final)],wave_idx=wave,training_modules=('spiking',))
            updates+=int(report.get('spiking_token_updates',0));events+=int(report.get('spiking_mesh_winner_tokens',0))
        training.append(dict(wave=wave,final=final,updates=updates,events=events));print(seed,'training',training[-1],flush=True)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    assert len(core.spiking_language_loop.token_ids)==50257 and theta()==fixed
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    address_rng=np.random.default_rng(seed+236031)
    # Fixed projections of event coordinates, equal 128D budget for
    # actual source-supported mass, raw soma and final zonal mesh address.
    P=address_rng.choice((-1.,1.),size=(4*2*128,128))/np.sqrt(128)
    def clock(field,capture,steps=64):
        restore()
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.w_syn.dtype,device=c.dendrite.w_syn.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12)
        core.moe_cortex.capture_cell_contacts=capture;core.moe_cortex.capture_query_integration=False
        zs=[];meshes=[];masses=[];source_address=[];ticks=[];source_frames=0
        for _ in range(steps):
            z=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            zs.append(z.zone_spikes.detach().float().cpu().numpy().copy());meshes.append(z.mesh_activity.detach().float().cpu().numpy().copy())
            if capture:
                frames=tuple(z.zone_event_frames);assert len(frames)==1
                f=frames[0];m=f.cell_source_mass.detach().float().cpu().numpy();sp=f.spikes_by_zone[:,0].detach().float().cpu().numpy();src=f.mesh_final_source[0].detach().cpu().numpy();act=f.mesh_activity[0].detach().float().cpu().numpy()
                assert m.shape==sp.shape==(2,128) and np.all(m>=0) and np.all(m[sp<=0]==0)
                final=np.stack([act*(src==j) for j in range(2)])
                # Mass is conserved across actual final zonal winners.
                np.testing.assert_allclose(m.sum(1),final.sum(1),atol=2e-6,rtol=2e-5)
                masses.append(m);source_address.append(final);ticks.append(f.tick_id);source_frames+=int(np.sum(m)>0)
        assert theta()==fixed
        if capture:
            assert all(b>a for a,b in zip(ticks,ticks[1:]))
        return dict(spikes=np.stack(zs),mesh=np.stack(meshes),mass=np.stack(masses) if capture else None,address=np.stack(source_address) if capture else None,source_frames=source_frames)
    def encode_trace(r,length):
        soma=r['spikes'][:length].reshape(length,2,128)
        mass=r['mass'][:length];addr=r['address'][:length]
        def norm(z):
            n=np.linalg.norm(z);return z/n if n>1e-10 else np.zeros_like(z)
        def transform(z,bins):
            # For short prefixes use fewer nonempty time bins, zero pad
            # to common width; all modes use identical P, no labels.
            out=np.zeros((4,2,128))
            for i,chunk in enumerate(np.array_split(z,bins)):out[i]=chunk.sum(0)
            return norm(out.reshape(-1)@P)
        def count(z):
            out=np.stack([chunk.sum(axis=(0,2)) for chunk in np.array_split(z,4)])
            return norm(out.ravel())
        return {'mass_integrated':transform(mass,1),'mass_temporal':transform(mass,4),'address_temporal':transform(addr,4),
                'raw_soma_temporal':transform(soma,4),'raw_soma_integrated':transform(soma,1),
                'mass_zone_count':count(mass),'soma_zone_count':count(soma),
                'mass_final':transform(mass[-1:],1),'raw_soma_final':transform(soma[-1:],1)}
    def fit_probe(F,T):
        A=np.column_stack((F,np.ones(len(F))));return A.T@np.linalg.solve(A@A.T+.01*np.eye(len(A)),T)
    def probe(W,F):return np.column_stack((F,np.ones(len(F))))@W
    out=[]
    try:
        # Capture parity on the same initial physical state, actual field
        # and sequence. One paired full trace, then shared actual frames.
        off=clock(M[train[0]],False,64);on=clock(M[train[0]],True,64)
        assert np.array_equal(off['spikes'],on['spikes']) and np.array_equal(off['mesh'],on['mesh'])
        zero=clock(np.zeros(256),True);r=[clock(M[i],True) for i in train+test]
        T=np.sign(Y[train+test]);n=len(train);g=np.array([rs[i]['group'] for i in train])
        order=np.argsort(g,kind='stable');shift=int(max(np.unique(g,return_counts=True)[1]));assert shift*2<=len(g)
        mis=np.empty(n,dtype=int);mis[order]=np.roll(order,shift);assert np.all(g[mis]!=g)
        for length in (4,16,32,64):
            xs=[encode_trace(v,length) for v in r];z=encode_trace(zero,length);results={}
            for mode in xs[0]:
                F=np.stack([a[mode] for a in xs]);events=np.linalg.norm(F,axis=1)>1e-10;hits=0;cv=[]
                for person in sorted(set(g)):
                    keep=(g!=person)&events[:n];audit=(g==person)&events[:n]
                    if not keep.any() or not audit.any():continue
                    W=fit_probe(F[:n][keep],T[:n][keep]);p=probe(W,F[:n][audit]);cv.extend((p*T[:n][audit]).tolist());hits+=int(np.sum(np.sign(p)==T[:n][audit]))
                W=fit_probe(F[:n][events[:n]],T[:n][events[:n]]) if events[:n].any() else np.zeros(F.shape[1]+1);p=probe(W,F[n:])
                S=fit_probe(F[:n][events[:n]],T[:n][mis][events[:n]]) if events[:n].any() else np.zeros(F.shape[1]+1);ps=probe(S,F[n:])
                obs=F[:n][events[:n]];ss=np.linalg.svd(obs-obs.mean(0),compute_uv=False) if len(obs) else np.zeros(0)
                results[mode]=dict(fit_cv_correct=hits,fit_cv_n=n,fit_cv_margin=float(np.mean(cv)) if cv else 0.,held_correct=int(np.sum((np.sign(p)==T[n:])&events[n:])),held_n=len(test),held_mispaired_correct=int(np.sum((np.sign(ps)==T[n:])&events[n:])),rank=int(np.sum(ss>1e-5)),held_margin=float(np.mean((p*T[n:])[events[n:]])) if events[n:].any() else 0.,available=int(events.sum()),delta_from_zero=float(np.mean(np.linalg.norm(F-z[mode],axis=1))))
            record=dict(length=length,arms=results);out.append(record);print(seed,record,flush=True)
        chosen=max([(a['length'],mode,v) for a in out for mode,v in a['arms'].items()],key=lambda x:(x[2]['fit_cv_correct'],x[2]['fit_cv_margin'],-x[0]))
        return dict(seed=seed,qualified=True,train=len(train),held=len(test),warm_spikes=warm,training=training,physical_ticks=(len(r)+3)*64,source_supported_frames=sum(a['source_frames'] for a in r),capture_parity_exact=True,selected_fit=dict(length=chosen[0],mode=chosen[1]),arms=out,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=214101);a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,rs)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='multi-clock actual physical source-supported soma/Mesh trace, fixed cue and native Theta after training, capture parity and detached actor CV, no native output change',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')

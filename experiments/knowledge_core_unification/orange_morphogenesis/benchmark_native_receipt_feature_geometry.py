"""M229 identical native physical receipt feature audit. Actual SLL
training builds vocabulary, then frozen first-token event is observed with
and without capture flags. On the *same* captured frames compare existing
cell contact, voltage, source clock and a source-mass temporal embedding.
All replacements are detached 516D diagnostic rows, never installed into
trained SLL or used for native logits. FIT actor CV selects probe geometry.
Retrospective whole observed motion, not prediction or semantic proof.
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
    # Fixed high-dimensional temporal source signature of only actual
    # transmitting soma cells. No cue, target label or decoder input.
    address_rng=np.random.default_rng(seed+229031)
    projection=address_rng.choice((-1.,1.),size=(2*2*128,128))/np.sqrt(128)
    def mass_clock(frames):
        total=np.zeros((2,2,128));spike=np.zeros_like(total)
        t0=frames[0].tick_id
        for f in frames:
            m=f.cell_source_mass.detach().float().cpu().numpy()
            v=f.spikes_by_zone[:,0].detach().float().cpu().numpy()
            assert m.shape==v.shape==(2,128) and np.all(m>=0) and np.all(m[v<=0]==0)
            a=1/(1+f.tick_id-t0);total[0]+=a*m;total[1]+=(1-a)*m;spike[0]+=a*v;spike[1]+=(1-a)*v
        def encode(t):
            z=t.reshape(-1)@projection;return z/max(np.linalg.norm(z),1e-12)
        return encode(total),encode(spike)
    def one(field,dwell,capture=True):
        restore()
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.w_syn.dtype,device=c.dendrite.w_syn.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12)
        tick=int(core.chemistry.tick)
        for _ in range(dwell):core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
        core.moe_cortex.capture_cell_contacts=capture;core.moe_cortex.capture_query_integration=capture
        q,poles,_=core._prepare_language_query(prompt,cue,use_ngrams=False,fast=True);q=core._decoder_query(q,poles)
        tokens,logits,out,l5=core._language_token_distribution(q,[],0)
        features=core.spiking_language_loop.last_features.detach().float().cpu().numpy().copy()
        spikes=out.combined_spikes.detach().float().cpu().numpy().copy();mesh=out.mesh_activity.detach().float().cpu().numpy().copy()
        assert len(core.spiking_language_loop.token_ids)==50257 and theta()==fixed
        event=bool(((getattr(core,'last_token_evidence_trace',[]) or [{}])[-1]).get('mesh_event_available',False) and logits.numel() and len(tokens)==logits.numel());ranks={}
        for s,t in target.items():
            col=tokens.index(t) if event and t in tokens else None
            ranks[str(s)]=dict(rank=int(1+(logits>logits[col]).sum()+(logits[:col]==logits[col]).sum()) if col is not None else None,score=float(logits[col]) if col is not None else None)
        codes={'native':features}
        if capture:
            frames=tuple(out.zone_event_frames)
            if event:
                mass,raw=mass_clock(frames)
                extras={'source_clock':source_clock_binding(frames,core.spiking_language_loop.mesh_vector_encoder,core.spiking_language_loop.temporal_encoder).detach().float().cpu().numpy(),
                        'cell_contacts':bind_contacts(frames).detach().float().cpu().numpy(),
                        'cell_rotate':bind_contacts(frames,control='rotate').detach().float().cpu().numpy(),
                        'cell_carrier':bind_contacts(frames,control='zone').detach().float().cpu().numpy(),
                        'voltage_contact':bind_voltage(frames,representation='contact').detach().float().cpu().numpy(),
                        'voltage_carrier':bind_voltage(frames,representation='carrier').detach().float().cpu().numpy(),
                        'mass_clock':mass,'raw_soma_clock':raw}
                for name,z in extras.items():
                    assert z.shape==(128,) and np.isfinite(z).all()
                    x=features.copy();x[384:512]=z;codes[name]=x
            else:
                for name in ('source_clock','cell_contacts','cell_rotate','cell_carrier','voltage_contact','voltage_carrier','mass_clock','raw_soma_clock'):codes[name]=np.zeros_like(features)
        return dict(codes=codes,s=spikes,m=mesh,event=event,ranks=ranks,ticks=int(core.chemistry.tick)-tick,full_logits=logits.detach().cpu().numpy().copy())

    def fit_probe(F,T):
        A=np.column_stack((F,np.ones(len(F))));return A.T@np.linalg.solve(A@A.T+.01*np.eye(len(A)),T)
    def probe(W,F):return np.column_stack((F,np.ones(len(F))))@W
    out=[]
    try:
        for dwell in (0,64):
            # Capture flags must not change actual learned decision or
            # physical state; compare an exact observed case from FIT.
            off=one(M[train[0]],dwell,False);on=one(M[train[0]],dwell,True)
            assert all(np.array_equal(off[k],on[k]) for k in ('s','m','full_logits')) and np.array_equal(off['codes']['native'],on['codes']['native']) and off['event']==on['event']
            r=[one(M[i],dwell) for i in train+test]
            T=np.sign(Y[train+test]);n=len(train);g=np.array([rs[i]['group'] for i in train]);events=np.array([a['event'] for a in r]);results={}
            # Same source target rows, permuted across actors for the
            # matched label-control diagnostic. Never changes the core.
            order=np.argsort(g,kind='stable');shift=int(max(np.unique(g,return_counts=True)[1]));assert shift*2<=len(g)
            mis=np.empty(n,dtype=int);mis[order]=np.roll(order,shift);assert np.all(g[mis]!=g)
            for mode in r[0]['codes']:
                F=np.stack([a['codes'][mode] for a in r]);hits=0;cv=[]
                for person in sorted(set(g)):
                    keep=(g!=person)&events[:n];audit=(g==person)&events[:n]
                    if not keep.any() or not audit.any():continue
                    W=fit_probe(F[:n][keep],T[:n][keep]);p=probe(W,F[:n][audit]);cv.extend((p*T[:n][audit]).tolist());hits+=int(np.sum(np.sign(p)==T[:n][audit]))
                W=fit_probe(F[:n][events[:n]],T[:n][events[:n]]) if events[:n].any() else np.zeros(F.shape[1]+1);p=probe(W,F[n:])
                S=fit_probe(F[:n][events[:n]],T[:n][mis][events[:n]]) if events[:n].any() else np.zeros(F.shape[1]+1);ps=probe(S,F[n:])
                obs=F[:n][events[:n]];ss=np.linalg.svd(obs-obs.mean(0),compute_uv=False) if len(obs) else np.zeros(0)
                results[mode]=dict(fit_cv_correct=hits,fit_cv_n=n,fit_cv_margin=float(np.mean(cv)) if cv else 0.,held_correct=int(np.sum((np.sign(p)==T[n:])&events[n:])),held_n=len(test),held_mispaired_correct=int(np.sum((np.sign(ps)==T[n:])&events[n:])),rank=int(np.sum(ss>1e-5)),held_margin=float(np.mean((p*T[n:])[events[n:]])) if events[n:].any() else 0.)
            chosen=max(results,key=lambda k:(results[k]['fit_cv_correct'],results[k]['fit_cv_margin']))
            record=dict(dwell=dwell,events=int(events.sum()),held_events=int(events[n:].sum()),capture_parity_exact=True,physical_ticks=sum(a['ticks'] for a in r)+off['ticks']+on['ticks'],selected_fit=chosen,arms=results)
            out.append(record);print(seed,record,flush=True)
        return dict(seed=seed,qualified=True,train=len(train),held=len(test),warm_spikes=warm,training=training,arms=out,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=214101);a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,rs)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='identical real native receipt feature comparison, capture parity, detached actor CV and matched mispair, retrospective episode, no native output change',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')

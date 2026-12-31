"""M222: actual future-predictive physical source M enters real 256D
dendritic afferent. Same authored raw 64D cue, frozen Θ, exact common
physiological prefix. True later measured frames enter only offline teacher
arm. Compare CAL-selected learned continuous field vs persistence, zero,
cross-actor mispaired FIT targets and same-power mispair. No answer lookup,
decoder edits or language claim. Physics and learned M are independent.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def model(seed,X,Y,B,G):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def weights(ix):
        _,rev,count=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/count[rev]
    w=weights(fi);w=np.sqrt(w/w.mean())
    scale=np.maximum(np.sqrt(np.average(Y[fi]**2,axis=0,weights=w*w)),.05);Y=Y/scale;B=B/scale
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=weights(ix)))
    b_i=min(range(2),key=lambda j:loss(B[ca,j],ca));base=B[:,b_i]
    beta=np.clip(np.sum(weights(ca)[:,None]*base[ca]*Y[ca],axis=0)/np.maximum(np.sum(weights(ca)[:,None]*base[ca]**2,axis=0),1e-12),0,1.5);damp=base*beta
    mu=np.average(X[fi],axis=0,weights=w*w);sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w*w)),.05);A=(X-mu)/sd
    order=np.argsort(G[fi],kind='stable');shift=int(max(np.unique(G[fi],return_counts=True)[1]));assert shift*2<=len(fi)
    sh=np.empty(len(fi),dtype=int);sh[order]=fi[np.roll(order,shift)];assert np.all(G[sh]!=G[fi])
    best=None
    for mode,F in [('raw_joint',A)]+[(f'hdc{d}',np.tanh(A@rng.choice((-1.,1.),size=(X.shape[1],d))/np.sqrt(X.shape[1]))) for d in (64,256,512)]:
        Z=np.column_stack((np.ones(len(F)),F));Aw=Z[fi]*w[:,None]
        for l in (.1,1.,10.,100.,1000.):
            inv=np.linalg.solve(Aw.T@Aw+l*np.eye(Aw.shape[1]),Aw.T)
            for gain in (0.,.5,1.):
                r=Y-gain*damp;W=inv@(r[fi]*w[:,None]);S=inv@(r[sh]*w[:,None])
                pc=gain*damp[ca]+Z[ca]@W;cost=loss(pc,ca)
                if best is None or (cost,mode,l,gain)<best[:4]:best=(cost,mode,l,gain,Z,W,S)
    cost,mode,l,gain,Z,W,S=best
    pred=gain*damp+Z@W;sham=gain*damp+Z@S
    selection=[];seen=set()
    # Selection is independent of every held target and forecast error.
    for i in rng.permutation(he):
        if G[i] in seen:continue
        selection.append(i);seen.add(G[i])
        if len(selection)>=6:break
    P,_=np.linalg.qr(rng.normal(size=(256,Y.shape[1])),mode='reduced')
    assert np.max(abs(P.T@P-np.eye(Y.shape[1])))<1e-12
    return dict(target=Y@P.T,damped=damp@P.T,learned=pred@P.T,sham=sham@P.T,selection=selection,scale=float(np.quantile(np.linalg.norm(Y[fi],axis=1),.9)),mode=mode,lam=l,gain=gain,cal=cost,groups=[len(s) for s in sets],held=len(he))

def run(core,seed,model):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+222031+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns]
    warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone()
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    fixed=theta()
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    ticks=0
    def install(field):
        for c in columns:
            d=c.dendrite;f=torch.as_tensor(field,dtype=d.w_syn.dtype,device=d.w_syn.device);n=float(torch.linalg.vector_norm(f));d.set_rich(f,absent=n<=1e-12);d.gain=max(1e-8,2.*min(n/max(model['scale'],1e-12),1.))
        assert theta()==fixed
    def collect(n):
        nonlocal ticks
        s=[];m=[];v=[]
        for _ in range(n):
            z=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            s.append(z.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        ticks+=n;assert theta()==fixed
        return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metric(x,t):return dict(branch_mse=float(np.mean((x[2]-t[2])**2)),mesh_mse=float(np.mean((x[1]-t[1])**2)),spike_hamming=float(np.mean(x[0]!=t[0])))
    cases=[]
    try:
        for i in model['selection']:
            a=model['learned'][i];b=model['damped'][i];s=model['sham'][i];t=model['target'][i];z=np.zeros_like(a);power=s*np.linalg.norm(a)/max(np.linalg.norm(s),1e-12)
            fields={'actual':a,'damped':b,'mispaired':s,'equal_power_mispaired':power,'zero':z,'teacher':t}
            refs={};common=None
            for mode,f in fields.items():
                restore();install(b);pre=collect(16)
                if common is None:common=pre
                else:assert same(pre,common)
                img=[physical_image(c.dendrite) for c in columns];install(f)
                assert all(equal_image(x,physical_image(c.dendrite)) for x,c in zip(img,columns))
                refs[mode]=collect(32)
            restore();install(b);assert same(collect(16),common);install(a);assert same(collect(32),refs['actual'])
            cases.append(dict(numeric={k:float(np.mean((f-t)**2)) for k,f in fields.items() if k!='teacher'},native={k:metric(tr,refs['teacher']) for k,tr in refs.items() if k!='teacher'},actual_vs_damped_spikes=not np.array_equal(refs['actual'][0],refs['damped'][0]),actual_vs_zero_spikes=not np.array_equal(refs['actual'][0],refs['zero'][0]),continuity_exact=True,reference_exact=True))
        return dict(seed=seed,mode=model['mode'],lam=model['lam'],persistence_gain=model['gain'],groups=model['groups'],held_eligible=model['held'],tested=len(cases),cases=cases,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(217101,217111,217121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        m=model(seed,X,Y,B,G);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,m);results.append(r);print(seed,r,flush=True)
        finally:core.close()
        result=dict(scope='actual held future 47D physical field, prior-only learned M -> 256D isometric afferent; matched physical prefix frozen Theta, real soma and Mesh, teacher only offline, no semantic or speech proof',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)

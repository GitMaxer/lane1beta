"""M225: physical routing of 14 source-predictable continuous directions
onto two real seven-branch dendrites through 256 disjoint signed coordinates.
Same Θ/64D cue and common zero-field prefix across reliability/PCA/random
charts, fixed masks and synaptic L2 budgets. M is a prospective correction
to damping, teacher is later physical residual observed only for audit.
No lexical labels, direct Mesh or decoder. Group source mispair is matched.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .physical_branch_chart import PhysicalBranchChart
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def chart_models(seed,X,Y,B,G):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def w(ix):
        _,rev,cnt=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/cnt[rev]
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=w(ix)))
    scale=np.maximum(np.sqrt(np.average(Y[fi]**2,axis=0,weights=w(fi))),.05);Y=Y/scale;B=B[:,1]/scale
    mu=np.average(X[fi],axis=0,weights=w(fi));sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w(fi))),.05);A=np.column_stack((np.ones(len(X)),(X-mu)/sd))
    def fit(ix,l,sham=False):
        wt=w(ix);beta=np.clip(np.sum(wt[:,None]*B[ix]*Y[ix],axis=0)/np.maximum(np.sum(wt[:,None]*B[ix]**2,axis=0),1e-12),0,1.5)
        z=B*beta;r=Y-z;sw=np.sqrt(wt/wt.mean());a=A[ix]*sw[:,None]
        target=r[ix]
        if sham:
            order=np.argsort(G[ix],kind='stable');shift=int(max(np.unique(G[ix],return_counts=True)[1]));assert shift*2<=len(ix)
            sh=np.empty(len(ix),dtype=int);sh[order]=ix[np.roll(order,shift)];assert np.all(G[sh]!=G[ix]);target=r[sh]
        W=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(target*sw[:,None]))
        return z,z+A@W
    options=[]
    for l in (.1,1.,10.,100.,1000.):
        b,p=fit(fi,l);options.append((loss(p[ca],ca),l,b,p))
    _,l,base,pred=min(options,key=lambda x:(x[0],x[1]));shbase,sham=fit(fi,l,sham=True);assert np.array_equal(base,shbase)
    fg=list(rng.permutation(sorted(sets[0])));witnessB=np.zeros_like(Y[fi]);witnessP=np.zeros_like(Y[fi])
    for block in np.array_split(fg,4):
        held=np.isin(G[fi],block);b,p=fit(fi[~held],l);witnessB[held]=b[fi[held]];witnessP[held]=p[fi[held]]
    E=Y[fi]-witnessB;F=Y[fi]-witnessP;wt=w(fi);wt=wt/wt.sum()
    D=E.T@(E*wt[:,None])-F.T@(F*wt[:,None]);ev,U=np.linalg.eigh((D+D.T)/2);U=U[:,::-1];ev=ev[::-1]
    C=Y[fi].T@(Y[fi]*wt[:,None]);_,PCA=np.linalg.eigh(C);PCA=PCA[:,::-1]
    R,_=np.linalg.qr(rng.normal(size=(Y.shape[1],Y.shape[1])))
    # Canonical signs are FIT-only: deterministic maximum-magnitude axis
    # orientation, identical policy applied to all three rotation bases.
    def canonical(V):
        V=V[:,:14].copy()
        for j in range(14):
            if V[np.argmax(abs(V[:,j])),j]<0:V[:,j]*=-1
        return V
    bases={k:canonical(v) for k,v in [('reliable',U),('pca',PCA),('random',R)]}
    selected=[];seen=set()
    for i in rng.permutation(he):
        if G[i] in seen:continue
        selected.append(i);seen.add(G[i])
        if len(selected)>=5:break
    return dict(base=base,pred=pred,target=Y,sham=sham,bases=bases,selected=selected,fit_bound=float(np.quantile(np.linalg.norm(Y[fi]-base[fi],axis=1),.9)),eigenvalues=ev.tolist(),lambda_=l,groups=[len(s) for s in sets])
def run(core,seed,m):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    columns=core.moe_cortex.columns;assert len(columns)==2
    chart=PhysicalBranchChart(seed+225031)
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+225131+k,gain=2.)
        chart.configure(d,k,norm=1.25);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns]
    cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone()
    warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    fixed=theta()
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    ticks=0;clipped=0
    def install(z):
        nonlocal clipped
        field=chart.encode(np.asarray(z));n=float(np.linalg.norm(field));clipped+=int(n>m['fit_bound'])
        for c in columns:
            d=c.dendrite;f=torch.as_tensor(field,dtype=d.w_syn.dtype,device=d.w_syn.device);d.set_rich(f,absent=n<=1e-12);d.gain=max(1e-8,2.*min(n/max(m['fit_bound'],1e-12),1.))
        assert theta()==fixed
    def collect(n):
        nonlocal ticks
        s=[];r=[];v=[]
        for _ in range(n):
            out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            s.append(out.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());r.append(out.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        ticks+=n;assert theta()==fixed
        return tuple(np.stack(t) for t in (s,r,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metric(x,t):return dict(branch_mse=float(np.mean((x[2]-t[2])**2)),mesh_mse=float(np.mean((x[1]-t[1])**2)),spike_hamming=float(np.mean(x[0]!=t[0])))
    # All fields share identical initial zero-M physiology, not just
    # matching reset states within one basis. No teacher effect on prefix.
    restore();prefix=collect(16);null=collect(32)
    cases=[]
    try:
        for i in m['selected']:
            row={}
            for name,V in m['bases'].items():
                a=(m['pred'][i]-m['base'][i])@V;s=(m['sham'][i]-m['base'][i])@V;t=(m['target'][i]-m['base'][i])@V
                power=s*np.linalg.norm(a)/max(np.linalg.norm(s),1e-12)
                fields={'actual':a,'mispaired':s,'equal_power_mispaired':power,'teacher':t};outputs={}
                for mode,z in fields.items():
                    restore();assert same(collect(16),prefix)
                    img=[physical_image(c.dendrite) for c in columns];install(z)
                    assert all(equal_image(x,physical_image(c.dendrite)) for x,c in zip(img,columns))
                    outputs[mode]=collect(32)
                restore();assert same(collect(16),prefix);install(a);assert same(collect(32),outputs['actual'])
                teach=outputs['teacher'];d=metric(null,teach)
                vals={k:metric(tr,teach) for k,tr in outputs.items() if k!='teacher'}
                vals['zero']=d
                vals['teacher_vs_zero_spikes']=not np.array_equal(teach[0],null[0]);vals['actual_vs_zero_spikes']=not np.array_equal(outputs['actual'][0],null[0])
                # Normalized native error preserves nonzero teacher sensitivity;
                # a silent chart does not earn a perfect ratio.
                vals['actual_branch_relative_to_zero']=vals['actual']['branch_mse']/d['branch_mse'] if d['branch_mse']>1e-10 else None
                vals['numeric_full']=float(np.mean((m['base'][i]+a@V.T-m['target'][i])**2))
                vals['numeric_projected_relative']=float(np.sum((a-t)**2)/np.sum(t*t)) if np.sum(t*t)>1e-12 else None
                vals['teacher_projected_energy']=float(t@t)
                row[name]=vals
            cases.append(row);print(seed,'case',len(cases),{k:(v['numeric_full'],v['actual_branch_relative_to_zero'],v['teacher_vs_zero_spikes']) for k,v in row.items()},flush=True)
        return dict(seed=seed,groups=m['groups'],lambda_=m['lambda_'],tested=len(cases),clipped=clipped,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_common_prefix=True,exact_rollback=True,cases=cases)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(217101,217111,217121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        m=chart_models(seed,X,Y,B,G);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,m);results.append(r)
        finally:core.close()
        result=dict(scope='14 source-defined continuous predictive residual directions -> actual 256D afferent, 2x7 real branch chart, equal fixed synaptic layout and norm; true future only teacher audit; PCA/random and source mispair; no language claims',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)

"""Physical finite-perturbation sensitivity and exact Gram-isometric alignment."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import unit,interact
from experiments.knowledge_core_unification.blue_distributed_tangent.gram_sham import compile_sham
from ziwago.organism.trainer_handoff import data_sha256
from ..y250.readout import prepare,fit_ridge,metrics,FEATURES

SEEDS=(21371,21373,21379)
ARMS=('stock','fixed35','aligned35','reverse35','sham35')

def basis(cues):
    a=np.stack([unit(x) for x in cues]);_,s,v=np.linalg.svd(a,full_matrices=True)
    rank=int(np.count_nonzero(s>s[0]*1e-10));F=v[:rank].T;C=v[rank:].T
    if C.shape[1]<8:raise ValueError('insufficient cue complement')
    return F,C

def _eig(a):
    s,v=np.linalg.eigh((a+a.T)/2);i=np.argsort(s)[::-1];s=s[i];v=v[:,i]
    for j in range(len(s)):
        k=int(np.argmax(np.abs(v[:,j])))
        if v[k,j]<0:v[:,j]*=-1
    return s,v

def orient(F,C,response,fit_codes):
    """Fit-only physical sensitivity and code covariance orientation."""
    response=np.asarray(response,dtype=float);fit_codes=np.asarray(fit_codes,dtype=float)
    if response.ndim!=2 or len(response)!=C.shape[1] or fit_codes.ndim!=2 or fit_codes.shape[1]!=64 or len(fit_codes)<2 or not np.isfinite(response).all() or not np.isfinite(fit_codes).all():raise ValueError('bounded fit-only inputs')
    X=fit_codes@C;X-=X.mean(0);S=X.T@X/len(X)
    H=response@response.T/response.shape[1]
    cv,U=_eig(S);sv,V=_eig(H);fix=F@F.T
    align=fix+C@V@U.T@C.T;reverse=fix+C@V[:,::-1]@U.T@C.T
    return align,reverse,S,H,cv,sv

def native(core,seed,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w,m,large,rows,cues,codes,targets=prepare(core,seed)
    F,C=basis(cues)
    parts=np.array([r['split'] for r in rows]);fit=parts==0;cal=parts==1;held=parts==2
    base=core.export_runtime_state();pin=digest()
    rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        if digest()!=pin:raise RuntimeError('rollback mismatch')
    def arr(t):return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    def run(x):
        restore();result={k:[] for k in ('mesh','l5','spikes')};a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for t in range(8):
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False)
            for k,v in (('mesh',out.mesh_activity),('l5',out.combined_l5_drive),('spikes',out.zone_spikes)):result[k].append(arr(v))
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert end==(start[0]+8,start[1]+8)
        return {k:np.stack(v).reshape(-1) for k,v in result.items()}
    response=[];calhashes=[];ticks=0;x=cues[np.flatnonzero(fit)[0]]
    for direction in C.T:
        plus=run(interact(x,direction,.15))['mesh'];minus=run(interact(x,-direction,.15))['mesh'];ticks+=16
        response.append((plus-minus).astype(float)/.3)
        calhashes.append((sha256(plus.astype('<f4').tobytes()).hexdigest(),sha256(minus.astype('<f4').tobytes()).hexdigest()))
    response=np.stack(response);cal_ticks=ticks;align,reverse,S,H,cv,sv=orient(F,C,response,codes[fit])
    sham=compile_sham(cues,seed+73411)
    assert sham is not None
    transforms={'fixed35':np.eye(64),'aligned35':align,'reverse35':reverse,'sham35':sham[0]}
    objective={};stimulus={'stock':cues};gram={}
    for mode,R in transforms.items():
        assert np.max(abs(R.T@R-np.eye(64)))<1e-9 and np.max(abs(cues@R.T-cues))<1e-8
        Q=C.T@R@C;objective[mode]=float(np.trace(H@Q@S@Q.T))
        stimulus[mode]=np.stack([interact(x,R@z,.35) for x,z in zip(cues,codes,strict=True)])
    ref=stimulus['fixed35']
    for mode in ('aligned35','reverse35','sham35'):
        arm=stimulus[mode];delta=float(np.max(abs(ref@ref.T-arm@arm.T)))
        fp=ref.astype('f4').astype(float);fa=arm.astype('f4').astype(float);native_delta=float(np.max(abs(fp@fp.T-fa@fa.T)))
        scale=max(1.,float(np.max(abs(ref@ref.T))))
        assert delta<=1e-9*scale and native_delta<=1e-6*scale
        gram[mode]=dict(fp64=delta,fp32=native_delta)
    assert objective['aligned35']+1e-10>=max(objective.values()) and objective['reverse35']-1e-10<=min(objective.values())
    print(seed,'CALIBRATION',cal_ticks,objective,flush=True)
    evidence={};stock=None
    for mode in ARMS:
        features={k:[] for k in FEATURES};hashes=[]
        for i,x in enumerate(stimulus[mode]):
            assert np.isclose(np.linalg.norm(x),np.linalg.norm(cues[i]),rtol=0,atol=1e-5)
            if mode!='stock':assert np.isclose(unit(x)@unit(cues[i]),np.sqrt(1-.35**2),rtol=0,atol=1e-5)
            z=run(x);ticks+=8
            if mode=='stock' and i==0:stock=z
            features['input'].append(x.copy())
            for k,v in z.items():features[k].append(v)
            hashes.append(sha256(b''.join(v.astype('<f4').tobytes() for v in z.values())).hexdigest())
        arm={}
        for k,x in features.items():
            x=np.stack(x);predict,lam,ce=fit_ridge(x[fit],targets[fit],x[cal],targets[cal]);p=predict(x[held])
            arm[k]=dict(lambda_chosen=lam,cal_mse=ce,held=metrics(targets[held],p),
                held_predictions=p.tolist(),feature_sha=sha256(x.astype('<f4').tobytes()).hexdigest())
        evidence[mode]=dict(features=arm,event_hashes=hashes)
        print(seed,mode,{k:round(v['held']['mse'],6) for k,v in arm.items()},flush=True)
    source=rows[0]['source'];w.body.revoke(w.receipts[source][0]);key=(*HOME,'sense','agent',source,'patient')
    assert m.recover(key)[0]=='stale';fresh=m.refresh();assert fresh.recover(key)[0]=='missing'
    denied=run(cues[0]);ticks+=8
    assert all(np.array_equal(denied[k],stock[k]) for k in stock)
    restore()
    return dict(seed=seed,physical_ticks=ticks,calibration_ticks=cal_ticks,owner_pin=pin,rollback_exact=True,clock=start,
                width_parity=True,revoked_exact_stock=True,gram=gram,cue_rank=F.shape[1],complement=C.shape[1],
                calibration=dict(objective=objective,sensitivity_eigenvalues=sv.tolist(),code_eigenvalues=cv.tolist(),
                                 response_sha=sha256(response.astype('<f8').tobytes()).hexdigest(),event_hashes=calhashes),
                rows=rows,arms=evidence,no_native_training=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='native frozen physical sensitivity aligned memory transport; synthetic source facts',assets=ASSETS,torch=torch.__version__,result=out),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()

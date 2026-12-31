"""Actual physical frozen Flat feature readout; no native training or authority."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS,world
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import code,unit,interact
from experiments.knowledge_core_unification.blue_distributed_tangent.gram_sham import compile_sham
from ziwago.organism.trainer_handoff import data_sha256

SEEDS=(21223,21227,21233)
CUES=(("Describe the recorded measurement.","What does the instrument show?"),
      ("State the present observation.","Interpret the sensor report."),
      ("What condition is documented?","Give the measured status."))
ARMS=('stock','bound75','sham1','sham2')
FEATURES=('input','mesh','l5','spikes')
LAMBDAS=(.001,.01,.1,1.,10.)
def target(field):
    x=np.zeros((len(FACETS),4))
    for facet,_,p in field.rows:
        x[FACETS.index(facet)]=[1.,*p]
    return x.ravel()

def fit_ridge(x,y,calx,caly):
    """Fit-only scaling and kernel ridge; target-independent basis and lambda cal."""
    mean=x.mean(0);z=x-mean
    scale=max(float(np.sqrt(np.mean(np.sum(z*z,axis=1)))),1e-12)
    z=z/scale;v=(calx-mean)/scale;ym=y.mean(0);K=z@z.T
    results=[]
    for lam in LAMBDAS:
        alpha=np.linalg.solve(K+lam*np.eye(len(z)),y-ym)
        pred=(v@z.T)@alpha+ym
        results.append((float(np.mean((pred-caly)**2)),lam,alpha))
    err,lam,alpha=min(results,key=lambda t:(t[0],t[1]))
    def predict(q):return (((q-mean)/scale)@z.T)@alpha+ym
    return predict,lam,err

def metrics(y,p):
    y=y.reshape(-1,len(FACETS),4);p=p.reshape(y.shape);present=y[:,:,0]>0
    mask=p[:,:,0]>=.5
    sens=float(np.mean(mask[present]));spec=float(np.mean(~mask[~present]))
    return dict(mse=float(np.mean((p-y)**2)),mask_balanced_accuracy=(sens+spec)/2,
                presence_recall=sens,absence_recall=spec,
                known_probability_mse=float(np.mean((p[:,:,1:][present]-y[:,:,1:][present])**2)))

def prepare(core,seed):
    w=world(seed+20000,24);b=w.body;m=Memory.acquire(b,('sense',),width=256,seed=seed);large=Memory.acquire(b,('sense',),width=512,seed=seed)
    names=tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))
    names=tuple(np.random.default_rng(seed+430).permutation(names).tolist())
    groups=(names[:12],names[12:18],names[18:]);rows=[];codes=[];targets=[];pins=[];cues=[]
    for split,(group,texts) in enumerate(zip(groups,CUES,strict=True)):
        for name in group:
            key=(*HOME,'sense','agent',name,'patient')
            a=m.recover(key);aa=large.recover(key);f=factual(b,_probe(key))
            assert a[0]==aa[0]=='recovered' and m.current() and large.current()
            np.testing.assert_allclose(values(a[1]),values(aa[1]),atol=1e-8,rtol=0.)
            np.testing.assert_allclose(values(a[1]),values(f.paired),atol=1e-8,rtol=0.)
            for text in texts:
                tok=core.encode_text(text)
                x=core.compute_stimulus_vec64(tok).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
                rows.append(dict(split=split,source=name,cue=text,ids=list(map(int,tok)),
                                 witnesses=list(f.evidence.pins),target=target(a[1]).tolist()))
                codes.append(code(a[1]));targets.append(target(a[1]));cues.append(x)
    return w,m,large,rows,np.stack(cues),np.stack(codes),np.stack(targets)

def native(core,seed,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w,m,large,rows,cues,codes,targets=prepare(core,seed)
    rotations=[];rank=[]
    for offset in (73411,92801):
        x=compile_sham(cues,seed+offset)
        if x is None:raise RuntimeError('full cue span insufficient')
        R,r,d=x;rotations.append(R);rank.append((r,d))
    stimulus={'stock':cues,'bound75':np.stack([interact(x,z,.75) for x,z in zip(cues,codes,strict=True)])}
    for i,R in enumerate(rotations,1):stimulus['sham'+str(i)]=np.stack([interact(x,R@z,.75) for x,z in zip(cues,codes,strict=True)])
    ref=stimulus['bound75'];gram={}
    for mode in ('sham1','sham2'):
        arm=stimulus[mode]
        delta=float(np.max(abs(ref@ref.T-arm@arm.T)))
        fp=ref.astype('f4').astype(float);fa=arm.astype('f4').astype(float)
        native_delta=float(np.max(abs(fp@fp.T-fa@fa.T)))
        scale=max(1.,float(np.max(abs(ref@ref.T))))
        assert delta<=1e-9*scale and native_delta<=1e-6*scale
        gram[mode]=dict(fp64=delta,fp32=native_delta)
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
    parts=np.array([r['split'] for r in rows]);fit=parts==0;cal=parts==1;held=parts==2
    evidence={};ticks=0;stock=None
    for mode in ARMS:
        features={k:[] for k in FEATURES};hashes=[]
        for i,x in enumerate(stimulus[mode]):
            assert np.isclose(np.linalg.norm(x),np.linalg.norm(cues[i]),rtol=0,atol=1e-5)
            if mode!='stock':assert np.isclose(unit(x)@unit(cues[i]),np.sqrt(1-.75**2),rtol=0,atol=1e-5)
            z=run(x);ticks+=8
            if mode=='stock' and i==0:stock=z
            features['input'].append(x.copy())
            for k,v in z.items():features[k].append(v)
            hashes.append(sha256(b''.join(v.astype('<f4').tobytes() for v in z.values())).hexdigest())
        arm={}
        for k,x in features.items():
            x=np.stack(x);predict,lam,ce=fit_ridge(x[fit],targets[fit],x[cal],targets[cal])
            # Held target only read after fit and calibration chose lambda.
            p=predict(x[held]);arm[k]=dict(lambda_chosen=lam,cal_mse=ce,held=metrics(targets[held],p),
                held_predictions=p.tolist(),feature_sha=sha256(x.astype('<f4').tobytes()).hexdigest())
        evidence[mode]=dict(features=arm,event_hashes=hashes)
        print(seed,mode,{k:round(v['held']['mse'],6) for k,v in arm.items()},flush=True)
    # Revocation of one independent witness must invalidate old M and cause exact stock bypass, not predicted read.
    source=rows[0]['source'];w.body.revoke(w.receipts[source][0]);key=(*HOME,'sense','agent',source,'patient')
    assert m.recover(key)[0]=='stale';fresh=m.refresh();assert fresh.recover(key)[0]=='missing'
    denied=run(cues[0]);ticks+=8
    assert all(np.array_equal(denied[k],stock[k]) for k in stock)
    restore()
    return dict(seed=seed,physical_ticks=ticks,owner_pin=pin,rollback_exact=True,clock=start,
                width_parity=True,revoked_exact_stock=True,gram=gram,cue_rank=rank,rows=rows,arms=evidence,
                no_native_training=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='native frozen physical feature reconstruction, synthetic observed fields',assets=ASSETS,torch=torch.__version__,result=out),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()

"""Fresh phase-matched multi-context sensitivity alignment, frozen native physics."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import unit,interact
from experiments.knowledge_core_unification.blue_distributed_tangent.gram_sham import compile_sham
from ziwago.organism.trainer_handoff import data_sha256
from ..y250.readout import prepare,fit_ridge,metrics
from ..y257.aligned import basis
from ..y268.capture import pack
from .stable import compile_maps

SEEDS=(21811,21813,21817)
ARMS=('fixed','amplitude','stable','reverse','sham')

def native(core,seed,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w,m,large,rows,cues,codes,targets=prepare(core,seed)
    F,C=basis(cues)
    parts=np.array([r['split'] for r in rows]);fit=parts==0;cal=parts==1;held=parts==2
    base=core.export_runtime_state();pin=digest()
    rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    W=core.spiking_language_loop.mesh_vector_encoder.detach().float().cpu().contiguous().clone()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        if digest()!=pin:raise RuntimeError('rollback mismatch')
    def run(x):
        nonlocal ticks
        restore();a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);v=[];counts=[];raw=[]
        for _ in range(4):
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            q=f.mesh_activity.detach().float().cpu().mean(dim=0).reshape(-1).contiguous()
            hit=int(torch.count_nonzero(f.mesh_final_source>=0).item());counts.append(hit)
            raw.append(q.numpy().copy());v.append(((q if hit else torch.zeros_like(q))@W).numpy().copy())
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert end==(start[0]+4,start[1]+4)
        ticks+=4;assert torch.equal(core.spiking_language_loop.mesh_vector_encoder.detach().float().cpu(),W)
        first=next((i for i,n in enumerate(counts) if n),None)
        return dict(winners=counts,raw=pack(np.stack(raw)),vectors=pack(np.stack(v)),first=first),None if first is None else v[first].astype(float)
    def pair(x,z,g):
        inputs=np.stack([interact(x,sign*z,g) for sign in (-1,1)])
        rec0,a=run(inputs[0]);rec1,b=run(inputs[1])
        record=dict(inputs=pack(inputs),minus=rec0,plus=rec1)
        if a is None or b is None or rec0['first']!=rec1['first']:return record,None
        return record,(b-a)/2
    J=[];records=[];cal_refused=0
    for ci in (0,1):
        for gain in (.15,.35):
            local=[]
            for di,direction in enumerate(C.T):
                row,z=pair(cues[ci],direction,gain);records.append(dict(cue_index=ci,gain=gain,direction=di,**row))
                if z is None:cal_refused+=1;local.append(np.zeros(256))
                else:local.append(z/gain)
            J.append(np.stack(local));print(seed,'cal',ci,gain,ticks,flush=True)
    totalcal=ticks
    result=dict(seed=seed,physical_ticks=ticks,owner_pin=pin,clock=start,encoder=pack(W.numpy()),cue_basis=F.tolist(),complement=C.tolist(),
                cues=cues.tolist(),codes=codes.tolist(),calibration=records,calibration_ticks=totalcal,calibration_refused=cal_refused,rows=rows,no_native_training=True)
    if cal_refused:
        restore();result.update(status='calibration_refused',rollback_exact=True);return result
    maps,objectives=compile_maps(F,C,np.stack(J),codes[fit]);sham=compile_sham(cues,seed+14633);assert sham is not None
    maps['sham']=sham[0];result['maps']={k:v.tolist() for k,v in maps.items()};result['objectives']=objectives
    stim={mode:np.stack([interact(x,sign*(R@z),.35) for x,z in zip(cues,codes,strict=True) for sign in (-1,1)]) for mode,R in maps.items()}
    ref=stim['fixed'];gram={}
    for mode,arm in stim.items():
        d=float(np.max(abs(ref@ref.T-arm@arm.T)));fp=ref.astype('f4').astype(float);fa=arm.astype('f4').astype(float);df=float(np.max(abs(fp@fp.T-fa@fa.T)))
        scale=max(1.,float(np.max(abs(ref@ref.T))));assert d<=1e-9*scale and df<=1e-6*scale
        gram[mode]=dict(fp64=d,fp32=df)
    result['gram']=gram;arms={};stock=[]
    for i,x in enumerate(cues):
        rec,z=run(x);stock.append(rec)
    result['stock']=stock
    # Stock and paired odd fields use identical target labels and splits; silent stock refuses.
    stockv=[]
    from ..y268.capture import unpack
    for rec in stock:
        if rec['first'] is None:break
        stockv.append(unpack(rec['vectors'])[rec['first']])
    def score(x):
        x=np.stack(x);p,lam,ce=fit_ridge(x[fit],targets[fit],x[cal],targets[cal]);z=p(x[held])
        return dict(lambda_chosen=lam,cal_mse=ce,held=metrics(targets[held],z),held_predictions=z.tolist())
    result['stock_score']=score(stockv) if len(stockv)==len(rows) else None
    for mode in ARMS:
        R=maps[mode];feat=[];inputs=[];rec=[];refused=0
        for x,z in zip(cues,codes,strict=True):
            r,v=pair(x,R@z,.35);rec.append(r);u=unpack(r['inputs']);inputs.append((u[1]-u[0])/2)
            if v is None:refused+=1
            else:feat.append(v)
        arms[mode]=dict(records=rec,refused=refused,input=score(inputs),mesh=None if refused else score(feat),odd_norm=None if refused else float(np.mean(np.linalg.norm(feat,axis=1))))
        print(seed,mode,ticks, None if refused else arms[mode]['mesh']['held']['mse'],flush=True)
    source=rows[0]['source'];w.body.revoke(w.receipts[source][0]);key=(*HOME,'sense','agent',source,'patient')
    assert m.recover(key)[0]=='stale';fresh=m.refresh();assert fresh.recover(key)[0]=='missing'
    denied,_=run(cues[0]);assert denied==stock[0];restore()
    qualified=bool(result['stock_score'] is not None and all(a['mesh'] is not None for a in arms.values()) and all(arms['stable']['mesh']['held']['mse']<v for v in [result['stock_score']['held']['mse']]+[a['mesh']['held']['mse'] for k,a in arms.items() if k!='stable']+[a['input']['held']['mse'] for a in arms.values()]))
    result.update(status='diagnostic',arms=arms,physical_ticks=ticks,rollback_exact=True,revoked_exact_stock=True,qualified=qualified)
    return result

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='frozen native event-phase multi-context sensitivity; synthetic factual source targets',assets=ASSETS,torch=torch.__version__,result=out),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()

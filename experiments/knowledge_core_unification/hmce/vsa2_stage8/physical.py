"""CPU experiment on exact common Flat: event competition, native local credit,
retained parameters, and independent free-decoder outcomes. No checkpoint IO.
"""
import argparse,copy,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage6.physical import reference_memory,learn,score
from ..vsa2_stage7.physical import readonly,clock
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from .event_credit import Policy,scope,commit
CUES=("Explain the charge in this case.","Which interpretation of charge is indicated?",
      "What does the charge refer to here?","Clarify the meaning of this charge.")
TICKS=4

def serial(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def param(c):return tuple((z.dendrite.alpha.detach().clone(),z.dendrite.w_syn.detach().clone()) for z in c.moe_cortex.columns)
def install(c,p):
    for z,(a,w) in zip(c.moe_cortex.columns,p,strict=True):z.dendrite.alpha=a.clone();z.dendrite.w_syn=w.clone()
def pin(p):return data_sha256(p)
def delta(a,b):return dict(alpha=float(torch.linalg.vector_norm(torch.cat([(x[0]-y[0]).flatten() for x,y in zip(a,b)]))),synapse=float(torch.linalg.vector_norm(torch.cat([(x[1]-y[1]).flatten() for x,y in zip(a,b)]))))
def counts(es):
    return dict(ticks=len(es),raw_spikes=sum(int(torch.count_nonzero(e['spikes'])) for e in es),
        raw_proposal=sum(int((e['raw']>=0).sum()) for e in es),winners=sum(int((e['final']>=0).sum()) for e in es),
        event_ticks=sum(bool((e['final']>=0).any()) for e in es),recurrent_cells=sum(int((e['final']==-2).sum()) for e in es),
        adaptive_ticks=sum(e['factor']<1. for e in es),mean_factor=float(np.mean([e['factor'] for e in es])),
        mean_retention=float(np.mean([e['retention'] for e in es])),eligible_cells=sum(int((e['mass']>0).sum()) for e in es))
def features(es):
    return {k:np.concatenate([e[k].detach().cpu().numpy().ravel() for e in es]) for k in ('mesh','spikes','mass')}
def run(seed,fp,*,generate=True):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    records,history,revoked=reference_memory(seed)
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        readonly(c)
        z=np.stack([code(a) for a,b in records]);f=np.stack([code(b) for a,b in records]);q=np.stack([c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy().reshape(64) for t in CUES])
        panel=np.stack([interact(x,v,.65) for x in q for v in z]);flat=np.stack([interact(x,v,.65) for x in q for v in f]);assert np.array_equal(panel.astype('f4'),flat.astype('f4'))
        R,rank,_=compile_sham(q,seed+83041);sham_panel=np.stack([interact(x,R@v,.65) for x in q for v in z]);gram=float(np.max(abs(panel.astype('f4').astype(float)@panel.astype('f4').astype(float).T-sham_panel.astype('f4').astype(float)@sham_panel.astype('f4').astype(float).T)));assert gram<1e-6
        base=c.export_runtime_state();p0=param(c);start=clock(c);rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
        basepin=digest()
        def reset(p=p0):
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            if digest()!=basepin:raise RuntimeError('runtime rollback mismatch')
            if pin(p)!=pin(p0):install(c,p)
            assert pin(param(c))==pin(p) and clock(c)==start
        ticks=0;policy=Policy();summary={};raws={}
        def trial(i,arm,mode,*,p=p0,source=panel,train=None):
            nonlocal ticks
            reset(p);x=torch.as_tensor(source[i],dtype=c.moe_cortex.w_router.dtype)
            with scope(c,mode,policy,authorize_commit=train is not None) as es:
                for _ in range(TICKS):c._single_tick_cortical_step(x,hippocampal_learning_override=False)
            assert len(es)==TICKS and clock(c)==(start[0]+TICKS,start[1]+TICKS)
            assert pin(param(c))==pin(p)
            cr=commit(c,es,sham=train=='shuffle') if train is not None else []
            pnext=param(c);ticks+=len(es);r=counts(es);r.update(index=i,changes=delta(p,pnext),credit_updates=len(cr),updated_calls=sum(x['native_update']>0 for x in cr),input_sha=sha256(x.detach().cpu().numpy().astype('f4').tobytes()).hexdigest())
            fp.write(json.dumps(dict(seed=seed,track='physical',arm=arm,summary=r,credit=cr,events=es),default=serial,allow_nan=False)+'\n');fp.flush()
            return r,features(es),pnext
        def panel_run(arm,mode,indices,p=p0,source=panel):
            rs=[trial(i,arm,mode,p=p,source=source) for i in indices];summary[arm]=[r[0] for r in rs];raws[arm]=[r[1] for r in rs];print(seed,arm,'ticks',sum(x[0]['ticks'] for x in rs),'events',sum(x[0]['event_ticks'] for x in rs),'winners',sum(x[0]['winners'] for x in rs),flush=True)
        # Fit only two groups x three independent memory fields; matched fixed
        # scalar is derived on the first group, never on held outcomes.
        panel_run('adaptive_fit','adaptive',range(3))
        # Match applied gain conditional on nontrivial projected overlap;
        # read the actual factor stream rather than invent a static energy.
        with scope(c,'adaptive',policy) as es:
            # This extra fit calibration is counted as a separate exposure.
            reset();x=torch.as_tensor(panel[3],dtype=c.moe_cortex.w_router.dtype)
            for _ in range(TICKS):c._single_tick_cortical_step(x,hippocampal_learning_override=False)
        ticks+=len(es)
        fixed=[v['factor'] for v in es if v['eligible'] and v['awake']]
        policy=replace(policy,fixed=float(np.mean(fixed)) if fixed else 1.)
        fp.write(json.dumps(dict(seed=seed,track='factor_fit',events=es,policy=policy.__dict__),default=serial,allow_nan=False)+'\n');fp.flush()
        print(seed,'fit fixed',policy.fixed,flush=True)
        panel_run('stock_fit','stock',range(3));panel_run('fixed_fit','fixed',range(3))
        for arm,mode in (('stock','stock'),('adaptive','adaptive'),('fixed','fixed')):panel_run(arm,mode,range(6,12))
        panel_run('orthogonal_sham','adaptive',range(6,12),source=sham_panel)
        trained={};training={}
        for mode,method in (('local','causal'),('shuffle','shuffle')):
            p=p0;rs=[]
            for i in range(6):
                r,_,p=trial(i,'train_'+mode,'adaptive',p=p,train=method);rs.append(r)
            trained[mode]=p;training[mode]=dict(rows=rs,delta=delta(p0,p),pin=pin(p));print(seed,'train',mode,training[mode]['delta'],sum(r['updated_calls'] for r in rs),flush=True)
        # Parameter retention after an unrelated input and exact dynamic reset.
        for mode,p in trained.items():
            reset(p)
            x=c.compute_stimulus_vec64(c.encode_text('An unrelated bird sits above an empty garden.'))
            with scope(c,'stock') as es:
                for _ in range(TICKS):c._single_tick_cortical_step(x,hippocampal_learning_override=False)
            ticks+=len(es);assert pin(param(c))==pin(p)
            fp.write(json.dumps(dict(seed=seed,track='retention_distractor',arm=mode,events=es),default=serial,allow_nan=False)+'\n');fp.flush()
            reset(p);assert pin(param(c))==training[mode]['pin'];training[mode]['retained_after_reset']=True
            panel_run('retained_'+mode,'adaptive',range(6,12),p=p)
        fit_y=np.arange(3);hold_y=np.tile(np.arange(3),2)
        diagnostic={}
        for arm in ('stock','adaptive','fixed','orthogonal_sham','retained_local','retained_shuffle'):
            fit_arm=arm+'_fit' if arm in ('stock','adaptive','fixed') else 'adaptive_fit'
            diagnostic[arm]={}
            for k in ('mesh','spikes','mass'):
                a=np.stack([x[k] for x in raws[fit_arm]]);b=np.stack([x[k] for x in raws[arm]])
                diagnostic[arm][k]=score(learn(a,fit_y),b,hold_y)
        reset();res=dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=ticks,fit_policy=policy.__dict__,gram_error=gram,flat_exact=True,rollback_exact=True,clock_before=start,clock_after=clock(c),summary=summary,training=training,diagnostic=diagnostic)
        if generate:
            from .speech import run as speech
            res['speech']=speech(c,reset,p0,trained['local'],policy,seed,fp)
            reset();res['speech_rollback']=digest()==basepin
        print(seed,'completed',ticks,flush=True);return res
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--no-generation',action='store_true');a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f,generate=not a.no_generation));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(10649,10737,10739)
ARMS=('stock','orthogonal','normmatch')
def run(core,seed,torch):
    import ziwago.cortex.spiking_language as mod
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
    core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    def wave(rows,idx,stage):
        # Same P155 ID convention and explicit wave index.
        pairs=[TokenizedDialogPair('p155-'+stage+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
        t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=idx,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-t
        return dict(ticks=ticks,**{k:r.get(k) for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_zonal_spike_count','spiking_mesh_winner_count','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','hippocampal_episodes_trained')})
    def ev_ticks(groups):return sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for q in groups.values() for r in q)
    oldwaves=[]
    # Match P155 milestones incl evaluation restores, to verify exposed replay.
    oldeval=[]
    for i in range(1,17):
        oldwaves.append(wave(OLD,i,'old'))
        if i in (2,4,8):
            v=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));oldeval.append(v);print(seed,'old',i,sum(q['free_correct'] for q in v['old']),flush=True)
    # Capture eventful features *only* for old train teacher calls.
    cls=type(core);teacher0=cls.teacher_forced_likelihood;dist0=cls._language_token_distribution;active=False;features=[]
    def teacher(self,prompt,reference,**kwargs):
        nonlocal active
        if self is not core:return teacher0(self,prompt,reference,**kwargs)
        assert not active;active=True
        try:return teacher0(self,prompt,reference,**kwargs)
        finally:active=False
    def dist(self,q,prefix,pos,*args,**kwargs):
        result=dist0(self,q,prefix,pos,*args,**kwargs)
        if self is core and active:
            ids,logits,out,l5=result;assert len(ids)==len(logits)==50257
            if bool(self.last_token_evidence_trace[-1].get('mesh_event_available',False)):
                x=self.spiking_language_loop.last_features.detach().float().cpu().contiguous().reshape(-1).clone();assert bool(torch.isfinite(x).all());features.append(x)
        return result
    cls.teacher_forced_likelihood=teacher;cls._language_token_distribution=dist
    try:old=test_rows(core,OLD,torch)
    finally:cls.teacher_forced_likelihood=teacher0;cls._language_token_distribution=dist0
    oldh=test_rows(core,OLD_HELD,torch);oldeval.append(dict(old=old,held=oldh));qual=sum(r['free_correct'] for r in old)==4
    print(seed,'old16',sum(r['free_correct'] for r in old),sum(r['free_correct'] for r in oldh),len(features),flush=True)
    result=dict(seed=seed,old_waves=oldwaves,old_milestones=oldeval,old_qualified=qual,old_training_ticks=sum(x['ticks'] for x in oldwaves),old_evaluation_ticks=sum(ev_ticks(v) for v in oldeval),arms={})
    if not qual:return result
    X=torch.stack(features);_,s,V=torch.linalg.svd(X.double(),full_matrices=False);rank=int((s>s[0]*1e-5).sum());U=V[:rank].T.float().contiguous();assert rank>0
    base=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();base_raw=(X@loop.w_projector.detach()).clone()
    result['basis']=dict(rank=rank,features=len(features),dimension=X.shape[1],sha256=sha256(X.numpy().astype('<f4').tobytes()).hexdigest(),singular_values=list(map(float,s)))
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
    for arm in ARMS:
        restore();orig=mod._update_projector;records=[]
        def update(weights,features,error,gain,**kwargs):
            x=features;u=U.to(x);z=x-u@(u.T@x);ratio=float(z.norm()/x.norm()) if float(x.norm()) else 1.
            used=z if arm=='orthogonal' else x*ratio if arm=='normmatch' else x
            if arm=='orthogonal':assert float((u.T@used).norm())<=max(1e-6,float(x.norm())*1e-5)
            raw,applied=orig(weights,used,error,gain,**kwargs);records.append(dict(ratio=ratio,raw=raw,applied=applied));return raw,applied
        mod._update_projector=update;waves=[];evaluations=[]
        try:
            for i in range(1,7):
                waves.append(wave(train,16+i,'new'))
                if i in (3,6):
                    # Projection diagnostic computed before any restored evaluation.
                    delta=X@loop.w_projector.detach()-base_raw;g=dict(new=test_rows(core,train,torch),held=test_rows(core,held,torch),old=test_rows(core,OLD,torch),old_held=test_rows(core,OLD_HELD,torch));scores={k:sum(r['free_correct'] for r in v) for k,v in g.items()};evaluations.append(dict(waves=i,groups=g,scores=scores,max_protected_logit_drift=float(delta.abs().max()),rms_protected_logit_drift=float(delta.square().mean().sqrt())));print(seed,arm,i,scores,evaluations[-1]['max_protected_logit_drift'],flush=True)
        finally:mod._update_projector=orig
        assert len(records)==sum(w['spiking_token_updates'] or 0 for w in waves)
        last=evaluations[-1];scores=last['scores'];result['arms'][arm]=dict(waves=waves,evaluations=evaluations,training_ticks=sum(w['ticks'] for w in waves),evaluation_ticks=sum(ev_ticks(v['groups']) for v in evaluations),credit_events=len(records),median_residual=float(np.median([r['ratio'] for r in records])) if records else None,update_norm=sum(r['applied'] for r in records),gate=scores['old']==4 and scores['new']>=6 and scores['held']>=6)
    restore();result['old_pin']=pin;return result
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P165_protected_old_native',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..purple_vsa2_phase_residual_p149.residual import Residual
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(10949,10957)
ARMS=('stock','corrected')
from ..purple_vsa2_population_adjoint_p189.correction import population_cotangent
def run(core,seed,arm,torch):
    import ziwago.cortex.spiking_language as mod
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True
    core.online_learning_enabled=False;core.external_online_learning_allowed=False
    cls=type(loop);learn0=cls.learn;update0=mod._update_projector;R=Residual("stock");current=None;receipts=[]
    def learn(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal current
        if self is not loop:return learn0(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        assert current is None;current='eos' if int(target_token)==int(core.eos_token_id) else 'content'
        try:return learn0(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        finally:current=None
    def update(weights,features,error,gain,**kwargs):
        assert current is not None;e=R.credit(features,current);bound=float(features.norm()*error.norm())*float(gain);raw,applied=update0(weights,e,error,gain,**kwargs);assert abs(raw-bound)<=max(1e-6,1e-5*bound);receipts.append((raw,applied,bound));return raw,applied
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    waves=[];milestones=[];train_ticks=0;eval_ticks=0;idx=0
    def wave(rows,stage):
        nonlocal idx,train_ticks
        idx+=1;pairs=[TokenizedDialogPair('p155-'+stage+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
        start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=idx,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-start;train_ticks+=ticks
        waves.append(dict(stage=stage,wave=idx,ticks=ticks,**{k:r.get(k) for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_zonal_spike_count','spiking_mesh_winner_count','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','hippocampal_episodes_trained','spiking_mesh_vector_encoder_applied_delta_norm_sum','spiking_temporal_encoder_applied_delta_norm_sum','spiking_mesh_update_norm_sum')}))
        print(seed,arm,stage,idx,ticks,waves[-1]['spiking_token_updates'],flush=True)
    def evaluate(stage,n,groups):
        nonlocal eval_ticks
        got={k:test_rows(core,rows,torch) for k,rows in groups.items()};eval_ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for q in got.values() for r in q)
        record=dict(stage=stage,n=n,scores={k:sum(r['free_correct'] for r in v) for k,v in got.items()},groups=got);milestones.append(record);print(seed,arm,stage,n,record['scores'],flush=True);return record
    from ziwago.cognition.language import scalable_events as se
    native_local=se.local_credit;native_encode=se.encode;local_calls=[];encode_calls=[]
    def local(self,frames,previous,onset,credit):
        if self is not loop:return native_local(self,frames,previous,onset,credit)
        assert self.architecture_id==self.ARCHITECTURE and self.trace_control=='native' and self._active_role_aligned_trace is None
        raw=self.last_mesh_vector_bins.mean(0)@self.temporal_encoder;g=credit.clone();g[384:512]=population_cotangent(raw,g[384:512]);local_calls.append((float(raw.norm()),float((g-credit).norm())));return native_local(self,frames,previous,onset,g)
    def enc(self,*args,**kwargs):
        z,fresh=native_encode(self,*args,**kwargs)
        if self is not loop:return z,fresh
        assert self.architecture_id==self.ARCHITECTURE and self.trace_control=='native';pop=z[:,384:512];norm=pop.norm(dim=1,keepdim=True);y=z.clone();y[:,384:512]=torch.where(norm>1e-6,pop/norm.clamp_min(1e-20),pop);encode_calls.append(int(fresh.sum()));return y,fresh
    if arm=='corrected':se.local_credit=local;se.encode=enc
    cls.learn=learn;mod._update_projector=update
    try:
        for i in range(1,17):
            wave(OLD,'old')
            if i in (2,4,8,16):last=evaluate('old',i,dict(old=OLD,old_held=OLD_HELD))
        acquired=last['groups']['old'];old_gate=last['scores']['old']==4
        for i in range(1,13):
            wave(train,'new')
            if i in (3,6,12):last=evaluate('new',i,dict(new=train,new_held=held,old=OLD,old_held=OLD_HELD))
        retained=all(not a['free_correct'] or b['free_correct'] for a,b in zip(acquired,last['groups']['old']))
        gate=old_gate and retained and last['scores']['new']>=6 and last['scores']['new_held']>=6
    finally:cls.learn=learn0;mod._update_projector=update0;se.local_credit=native_local;se.encode=native_encode
    assert len(receipts)==sum(w['spiking_token_updates'] or 0 for w in waves)
    return dict(seed=seed,arm=arm,corrected_local_calls=len(local_calls),corrected_encode_calls=len(encode_calls),median_raw_pop_norm=float(np.median([x[0] for x in local_calls])) if local_calls else None,median_credit_change=float(np.median([x[1] for x in local_calls])) if local_calls else None,training_ticks=train_ticks,evaluation_ticks=eval_ticks,waves=waves,milestones=milestones,old_gate=old_gate,retained=retained,gate=gate,credit=dict(events=len(receipts),applied=sum(r['applied'] for r in R.records),raw_norm_sum=sum(x[0] for x in receipts),applied_norm_sum=sum(x[1] for x in receipts)))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,a.arm,torch);a.out.write_text(json.dumps(dict(scope='P190_native_population_corrected_train',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

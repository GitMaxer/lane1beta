import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(11497,11503)
ARMS=('native','source-clock')
def run(core,seed,arm,torch):
    from ziwago.cognition.language import scalable_events as se
    loop=core.spiking_language_loop;loop.select_onset_code(arm);loop.validate_online_learning();loop.projector_optimizer='sgd';loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False;cls=type(loop);learn0=cls.learn;local0=se.local_credit;pending=None;records=[]
    def local(self,frames,previous,onset,credit):
        nonlocal pending
        z=local0(self,frames,previous,onset,credit)
        if self is not loop:return z
        assert pending is not None and pending['local'] is None;latent,rate,direct,binding=z[:4];extra=z[4] if len(z)==5 else None;assert len(z)==(5 if onset and arm=='source-clock' else 4);T=self.temporal_encoder;E=self.mesh_vector_encoder;features=self.last_features;vector=self.last_mesh_vector_bins.to(features);population=self.last_mesh_population_ticks.to(features);vt=self._temporal_bin_credit_to_ticks(latent@T.to(features).T,len(population));dT=vector.T@latent
        if extra is not None:dT.add_(extra.to(dT));assert not extra[:,64:].any() and not latent.any()
        dE=population.T@vt;dE.add_(binding);dT=dT/float(self.temporal_bins);dE=dE/float(self.temporal_bins);alpha=self.learning_rate*.1*pending['mod'];expectedT=T.detach().clone().add_(dT.to(T),alpha=alpha).clamp_(-2.,2.);expectedE=E.detach().clone().add_(dE.to(E),alpha=alpha).clamp_(-2.,2.);pending['local']=dict(onset=bool(onset),expectedT=expectedT,expectedE=expectedE,raw_dT_norm=float(dT.norm()),raw_dE_norm=float(dE.norm()),extra_norm=float(extra.norm()) if extra is not None else None,actual_ticks=len(frames));return z
    def learn(self,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal pending
        if self is not loop:return learn0(self,out,target_token,token_ids,task_modulation,modulators)
        assert pending is None;pending=dict(mod=min(2.5,max(0.,float(task_modulation))),local=None,beforeT=self.temporal_encoder.detach().clone(),beforeE=self.mesh_vector_encoder.detach().clone())
        try:
            r=learn0(self,out,target_token,token_ids,task_modulation,modulators);c=pending['local'];beforeT=pending['beforeT'];beforeE=pending['beforeE']
            if not r.get('updated'):
                assert c is None and torch.equal(beforeT,self.temporal_encoder) and torch.equal(beforeE,self.mesh_vector_encoder);records.append(dict(updated=False,reason=r.get('skip_reason'),onset=bool(out.language_onset)));return r
            assert c is not None;T=self.temporal_encoder;E=self.mesh_vector_encoder;tmax=float((T-c.pop('expectedT')).abs().max());emax=float((E-c.pop('expectedE')).abs().max());assert tmax<=1e-7 and emax<=1e-7;c.update(updated=True,t_max=tmax,e_max=emax,t_applied=float((T-beforeT).norm()),e_applied=float((E-beforeE).norm()),target_eos=int(target_token)==int(core.eos_token_id));records.append(c);return r
        finally:pending=None
    cls.learn=learn;se.local_credit=local;waves=[];ticks=0;evals=[];evalticks=0;train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    try:
        for i in range(1,29):
            rows=OLD if i<=16 else train;pairs=[TokenizedDialogPair('p155-'+('old' if i<=16 else 'new')+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)];start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-start;ticks+=n;waves.append(dict(wave=i,ticks=n,**{k:r.get(k) for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_zonal_spike_count','spiking_mesh_winner_count','spiking_temporal_encoder_applied_delta_norm_sum','spiking_mesh_vector_encoder_applied_delta_norm_sum','spiking_mesh_update_norm_sum')}));print(seed,arm,i,waves[-1],flush=True)
            if i in (2,4,8,16,19,22,28):groups=dict(old=test_rows(core,OLD,torch),old_held=test_rows(core,OLD_HELD,torch));
            else:continue
            if i>16:groups.update(new=test_rows(core,train,torch),new_held=test_rows(core,held,torch))
            evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for rows in groups.values() for q in rows);evals.append(dict(wave=i,scores={k:sum(r['free_correct'] for r in v) for k,v in groups.items()},groups=groups))
    finally:cls.learn=learn0;se.local_credit=local0
    ev=[r for r in records if r['updated']];assert len(ev)==sum(w['spiking_token_updates'] or 0 for w in waves);receiver=bool(ev) and (arm=='native' or any(r['onset'] and r['extra_norm']>0 and r['t_applied']>0 for r in ev));old=next(v for v in evals if v['wave']==16)['scores'];last=evals[-1]['scores'];gate=receiver and old['old']==4 and last['old']==4 and last['new']>=6 and last['new_held']>=6;return dict(seed=seed,arm=arm,training_ticks=ticks,evaluation_ticks=evalticks,waves=waves,records=records,evaluations=evals,receiver_gate=receiver,gate=gate)
def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--candidate-root',type=Path,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert runtime[1]==233 and runtime[0]!='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';expected=json.loads((Path(__file__).parent.parent/'purple_vsa2_source_clock_receiver_trial_p223'/'candidate_runtime_sha.json').read_text());assert list(runtime)==expected
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,a.arm,torch);a.out.write_text(json.dumps(dict(scope='P230_source_clock_long_train',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

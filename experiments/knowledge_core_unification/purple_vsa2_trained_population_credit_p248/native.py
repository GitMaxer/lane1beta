import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..purple_vsa2_population_adjoint_p189.correction import population_cotangent
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.cognition.language import scalable_events as se
SEEDS=(11821,11827)
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    local0=se.local_credit;records=[];waveid=0
    def observe(self,frames,previous,onset,credit):
        result=local0(self,frames,previous,onset,credit)
        if self is not loop:return result
        assert len(result)==4 and len(self.token_ids)==50257
        raw=self.last_mesh_vector_bins.mean(0)@self.temporal_encoder;n=float(raw.norm());c=credit[384:512];cn=float(c.norm());v=population_cotangent(raw,c);scale=min(1.,2*n) if n>1e-6 else 1.;bounded=v*scale;g=credit.clone();g[384:512]=v;cap=credit.clone();cap[384:512]=bounded
        exact=local0(self,frames,previous,onset,g);capped=local0(self,frames,previous,onset,cap)
        def local(z):
            latent,rate,direct,binding=z;E=self.mesh_vector_encoder;T=self.temporal_encoder;vt=self._temporal_bin_credit_to_ticks(latent@T.T,len(self.last_mesh_population_ticks));return (self.last_mesh_population_ticks.T@vt+binding,self.last_mesh_vector_bins.T@latent)
        e,t=local(result);en,tn=local(exact);ec,tc=local(capped)
        event_sources=[]
        for f in frames:
            src=f.mesh_final_source;sp=f.spikes_by_zone.reshape(f.spikes_by_zone.shape[0],-1).ne(0).any(1);live=torch.zeros_like(src,dtype=torch.bool)
            for i,b in enumerate(sp):
                if bool(b):live|=(src==i)
            live&=f.mesh_activity.ne(0);event_sources.append(int(live.sum()))
        records.append(dict(wave=waveid,onset=bool(onset),ticks=[int(f.tick_id) for f in frames],actual_source_counts=event_sources,raw_population_norm=n,raw_credit=cn,corrected_credit=float(v.norm()),bounded_credit=float(bounded.norm()),gain=float(v.norm())/cn if cn>1e-20 else None,cap_gain=float(bounded.norm())/cn if cn>1e-20 else None,E_stock=float(e.norm()),T_stock=float(t.norm()),E_vjp_delta=float((en-e).norm()),T_vjp_delta=float((tn-t).norm()),E_cap_delta=float((ec-en).norm()),T_cap_delta=float((tc-tn).norm())))
        return result
    waves=[];evals=[];ticks=0;evalticks=0;se.local_credit=observe
    try:
        for i in range(1,17):
            waveid=i;rows=OLD if i<=8 else train;pairs=[TokenizedDialogPair('p248-'+('old' if i<=8 else 'new')+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
            t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-t;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));print(seed,i,waves[-1],len(records),flush=True)
            if i in (8,16):
                groups=dict(old=test_rows(core,OLD,torch),old_held=test_rows(core,OLD_HELD,torch))
                if i==16:groups.update(new=test_rows(core,train,torch),new_held=test_rows(core,held,torch))
                evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for rows in groups.values() for q in rows);evals.append(dict(wave=i,scores={k:sum(r['free_correct'] for r in v) for k,v in groups.items()},groups=groups))
    finally:se.local_credit=local0
    assert len(records)==sum(r['updates'] or 0 for r in waves);nz=[r for r in records if r['raw_credit']>1e-20];weak=[r for r in nz if 1e-6<r['raw_population_norm']<.5];high=[r for r in weak if r['gain']>2];return dict(seed=seed,training_ticks=ticks,evaluation_ticks=evalticks,waves=waves,evaluations=evals,records=records,nonzero=len(nz),weak=len(weak),high=len(high),gate=bool(nz) and len(weak)/len(nz)>=.1 and bool(high))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P248_trained_population_credit',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

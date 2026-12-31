import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_population_adjoint_p189.correction import population_cotangent
from ziwago.cognition.language import scalable_events as se
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11551,11563)
def run(core,seed,torch):
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw));assert len(core.spiking_language_loop.token_ids)==50257
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    def frames(x,n,onset):
        nonlocal ticks
        ff=[]
        for i in range(n):out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);ff.extend(out.zone_event_frames)
        ticks+=n;z=copy.copy(out);z.zone_event_frames=tuple(ff);z.language_onset=onset;return z
    rows=[]
    for text,target in (('The recorded trend is falling and the warning is low. Give its assigned label.','red'),('What color was assigned to the quartz lamp?','white')):
        q=core.compute_stimulus_vec64(core.encode_text(text));target_ids=core.encode_text(target);assert len(target_ids)==1
        for gain in (.25,.5,1.,1.5):
            for n in (1,2,4,8):
                for onset in (True,False):
                    restore();loop=core.spiking_language_loop
                    if not onset:
                        prior=frames(q*gain,4,True);f=loop.cortical_features(prior);loop.last_features=f.clone()
                    out=frames(q*gain,n,onset);previous=loop.last_features[64:128].clone();native=loop.cortical_features(out);loop.last_features=native.clone();a,src,ff,spikes=se.packets(out.zone_event_frames);live=(src>=0).any(1);ev=bool(loop.last_spike_nonzero);r=dict(prompt_sha=sha256(text.encode()).hexdigest(),gain=gain,ticks=n,onset=onset,eventful=ev,event_frames=int(live.sum()))
                    if ev:
                        W=loop.w_projector;read=loop.decoder_input(native);logits=read.to(W)@W;assert len(logits)==50257;idx=loop.token_to_col[target_ids[0]];error=-logits.softmax(0);error[idx]+=1.;credit=loop.decoder_input((W@error).to(native));raw=loop.last_mesh_vector_bins.mean(0)@loop.temporal_encoder;norm=float(raw.norm());g0=credit[384:512];g1=population_cotangent(raw,g0);scale=min(1.,2*norm) if norm>1e-6 else 1.;g2=g1*scale;q1=credit.clone();q1[384:512]=g1;q2=credit.clone();q2[384:512]=g2;assert torch.equal(q1[:384],q2[:384]) and torch.equal(q1[512:],q2[512:]);
                        if norm>=.5:assert torch.equal(q1,q2)
                        def norms(c):
                            latent,rate,direct,binding=se.local_credit(loop,out.zone_event_frames,previous,onset,c);vt=loop._temporal_bin_credit_to_ticks(latent@loop.temporal_encoder.T,len(a));pb=loop.last_mesh_population_bins;rt=loop._temporal_bin_credit_to_ticks(rate[:,None]*pb.sign()*(loop.rate_feature_scale/loop.mesh_population_size),len(a));dx=(vt@loop.mesh_vector_encoder.T+rt+direct)*live[:,None];dT=loop.last_mesh_vector_bins.T@latent;dE=loop.last_mesh_population_ticks.T@vt+binding;return [float(t.norm()) for t in (dx,dE,dT)]
                        b=float(g0.norm());r.update(raw_pop_norm=norm,scale=scale,pop_stock=float(g0.norm()),pop_exact=float(g1.norm()),pop_bound=float(g2.norm()),gain_exact=float(g1.norm())/max(b,1e-20),gain_bound=float(g2.norm())/max(b,1e-20),native_local=norms(credit),exact_local=norms(q1),bounded_local=norms(q2),target_rank=1+int((logits>logits[idx]).sum()))
                    rows.append(r)
            print(seed,text[:10],gain,ticks,flush=True)
    restore();ev=[r for r in rows if r['eventful']];weak=[r for r in ev if 1e-6<r['raw_pop_norm']<.5];mx=max((r['gain_exact'] for r in ev),default=0);mb=max((r['gain_bound'] for r in ev),default=0);gate=bool(ev) and len(weak)>=.1*len(ev) and mx>=2*mb and mb<=2.00001;return dict(seed=seed,ticks=ticks,rows=rows,eventful=len(ev),weak=len(weak),max_gain_exact=mx,max_gain_bound=mb,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P234_population_trust',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

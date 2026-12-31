import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .load import patched_module
from ziwago.cognition.language.speech_trace import source_clock_binding
from dataclasses import replace
from ziwago.cognition.language import scalable_events as native_se
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11377,11383)
def run(core,seed,torch):
    import torch.nn.functional as F
    se=patched_module();core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    loop=core.spiking_language_loop;loop.select_onset_code('source-clock')
    try:loop.validate_online_learning()
    except ValueError:pass
    else:raise AssertionError('native admission changed')
    se.validate_code(loop);base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    def stimulus(t):return core.compute_stimulus_vec64(core.encode_text(t))
    def frames(x,n,onset):
        nonlocal ticks
        ff=[]
        for i in range(n):out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);ff.extend(out.zone_event_frames)
        ticks+=n;z=copy.copy(out);z.zone_event_frames=tuple(ff);z.language_onset=onset;return z
    rows=[];rng=torch.Generator().manual_seed(seed+50001)
    for text in ('Talia called Nora by phone.','Lucian was named by Mila with a nickname.'):
        q=stimulus(text)
        for n in (4,8,12):
            for onset in (True,False):
                restore();loop=core.spiking_language_loop
                if not onset:
                    prior=frames(q,4,True);f=loop.cortical_features(prior);loop.last_features=f.clone()
                out=frames(q,n,onset);previous=loop.last_features[64:128].clone();native=loop.cortical_features(out);loop.last_features=native.clone();a,src,ff,spikes=se.packets(out.zone_event_frames);nb=loop.temporal_bins
                clock=torch.tensor([[f.tick_id for f in out.zone_event_frames]],dtype=torch.int64);v,ev=se.encode(loop,a[None],src[None],ff[None],spikes[None],previous[None],torch.tensor([onset]),tick_ids=clock);r=dict(prompt_sha=sha256(text.encode()).hexdigest(),ticks=n,onset=onset,eventful=bool(ev[0]),forward_max=float((v[0]-native).abs().max()));assert bool(ev[0])==bool(loop.last_spike_nonzero)
                if bool(ev[0]):
                    credit=torch.randn(len(native),generator=rng);x=a.detach().clone().requires_grad_();E=loop.mesh_vector_encoder.detach().clone().requires_grad_();T=loop.temporal_encoder.detach().clone().requires_grad_();live=(src>=0).any(1);pop=torch.where(live[:,None],x,0.);idx=src.long().clamp_min(0);mass=x.new_zeros(n,ff.shape[1]).scatter_add_(1,idx,x*(src>=0));field=F.adaptive_avg_pool1d((ff*mass[:,:,None]).flatten(1).T[None],nb)[0].T.reshape(nb,ff.shape[1],64);u=F.normalize(field.sum((0,1)),dim=0);p=torch.zeros_like(u) if onset or not bool(u.detach().any()) else previous;hist=F.normalize(u+p.roll(1),dim=0);basis=E.reshape(-1,128,loop.mesh_vector_dim).sum(0);binding=F.normalize((torch.cat((u,p))@basis).square(),dim=0);vb=F.adaptive_avg_pool1d((pop@E).T[None],nb)[0].T;raw=source_clock_binding.__wrapped__(tuple(replace(f,mesh_activity=x[i:i+1]) for i,f in enumerate(out.zone_event_frames)),E,T) if onset else vb.mean(0)@T;population=raw/raw.norm() if float(raw.detach().norm())>1e-6 else raw;pb=F.adaptive_avg_pool1d(pop.T[None],nb)[0].T;rate=pb.abs().mean(1)*loop.rate_feature_scale;value=torch.cat((u,hist,binding,population,rate));ref=torch.autograd.grad(value@credit,(x,E,T));lc=se.local_credit(loop,out.zone_event_frames,previous,onset,credit);assert len(lc)==(5 if onset else 4);latent,rc,direct,bd=lc[:4];extra=lc[4] if onset else torch.zeros_like(T);vt=loop._temporal_bin_credit_to_ticks(latent@loop.temporal_encoder.T,len(a));rt=loop._temporal_bin_credit_to_ticks(rc[:,None]*pb.detach().sign()*(loop.rate_feature_scale/loop.mesh_population_size),len(a));actual=((vt@loop.mesh_vector_encoder.T+rt+direct)*live[:,None],pop.detach().T@vt+bd,vb.detach().T@latent+extra);r.update(reference_forward_max=float((v[0]-value.detach()).abs().max()),relative=[float((u-v).norm()/max(float(v.norm()),1e-8)) for u,v in zip(actual,ref)],absolute=[float((u-v).abs().max()) for u,v in zip(actual,ref)],afferent_raw_norm=float(field.detach().sum((0,1)).norm()))
                    try:se.encode(loop,a[None],src[None],ff[None],torch.zeros_like(spikes)[None],previous[None],torch.tensor([onset]),tick_ids=clock)
                    except ValueError:pass
                    else:raise AssertionError('malformed same-tick source accepted')
                    for bad in (None,clock.flip(1)):
                        try:se.encode(loop,a[None],src[None],ff[None],spikes[None],previous[None],torch.tensor([onset]),tick_ids=bad)
                        except ValueError:pass
                        else:raise AssertionError('missing/malformed source clock accepted')
                rows.append(r);print(seed,n,onset,r,flush=True)
    restore();loop=core.spiking_language_loop
    from types import SimpleNamespace
    proxy=SimpleNamespace(trace_control=loop.trace_control,mode=loop.mode,architecture_id=loop.UNIT_POPULATION,ARCHITECTURE=loop.ARCHITECTURE,UNIT_POPULATION=loop.UNIT_POPULATION,ROLE_PRODUCT=loop.ROLE_PRODUCT,SCENE=loop.SCENE)
    try:se.validate_code(proxy)
    except ValueError:pass
    else:raise AssertionError('unsupported unit-population admitted')
    restore();event=[r for r in rows if r['eventful']];gate=bool(event) and all(r['forward_max']<1e-5 and r['reference_forward_max']<1e-5 and all(v<1e-4 or w<1e-6 for v,w in zip(r['relative'],r['absolute'])) for r in event);return dict(seed=seed,ticks=ticks,rows=rows,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P222_source_clock_receiver',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

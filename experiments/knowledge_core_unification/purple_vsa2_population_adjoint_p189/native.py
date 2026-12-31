import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .correction import encode_corrected,local_corrected
from ziwago.cognition.language import scalable_events as se
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10941,10943)
def run(core,seed,torch):
    import torch.nn.functional as F
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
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
                out=frames(q,n,onset);previous=loop.last_features[64:128].clone();native=loop.cortical_features(out);loop.last_features=native.clone();a,src,ff,spikes=se.packets(out.zone_event_frames)
                args=(a[None],src[None],ff[None],spikes[None],previous[None],torch.tensor([onset]));v,ev=se.encode(loop,*args);c,ce=encode_corrected(loop,*args);assert torch.equal(ev,ce)
                result=dict(prompt_sha=sha256(text.encode()).hexdigest(),ticks=n,onset=onset,eventful=bool(ev[0]),stock_forward_max=float((v[0]-native).abs().max()),corrected_forward_max=float((c[0]-native).abs().max()),stock_pop_norm=float(v[0,384:512].norm()),native_pop_norm=float(native[384:512].norm()))
                if bool(ev[0]):
                    # Independent local differentiable reference. Discrete final
                    # sources fixed; only actual population projection derivative.
                    credit=torch.zeros_like(native);credit[384:512]=torch.randn(128,generator=rng)
                    x=a.detach().clone().requires_grad_();E=loop.mesh_vector_encoder.detach().clone().requires_grad_();T=loop.temporal_encoder.detach().clone().requires_grad_();live=(src>=0).any(1);pop=torch.where(live[:,None],x,0.);vb=F.adaptive_avg_pool1d((pop@E).T[None],loop.temporal_bins)[0].T;raw=vb.mean(0)@T;value=raw/raw.norm() if float(raw.detach().norm())>1e-6 else raw;loss=value@credit[384:512];ref=torch.autograd.grad(loss,(x,E,T))
                    def collect(fn):
                        latent,rate,direct,binding=fn(loop,out.zone_event_frames,previous,onset,credit)
                        # Parent's actual local transpose prior to its fixed teaching-rate divisor.
                        vbc=latent@loop.temporal_encoder.T;vt=loop._temporal_bin_credit_to_ticks(vbc,len(a));dx=(vt@loop.mesh_vector_encoder.T+direct)*live[:,None];dE=pop.detach().T@vt+binding;dT=vb.detach().T@latent
                        e=[float((actual-want).norm()/max(float(want.norm()),1e-8)) for actual,want in zip((dx,dE,dT),ref)];absolute=[float((actual-want).abs().max()) for actual,want in zip((dx,dE,dT),ref)];return e,absolute
                    e,aa=collect(se.local_credit);f,bb=collect(local_corrected);result.update(stock_relative=e,corrected_relative=f,stock_abs=aa,corrected_abs=bb)
                rows.append(result);print(seed,n,onset,result,flush=True)
    restore();eventful=[r for r in rows if r['eventful']];gate=bool(eventful) and all(r['corrected_forward_max']<1e-4 and max(r['corrected_relative'])<1e-4 for r in eventful) and any(r['stock_forward_max']>1e-3 or max(r['stock_relative'])>1e-2 for r in eventful)
    return dict(seed=seed,ticks=ticks,rows=rows,rollback=True,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P189_native_population_adjoint',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()

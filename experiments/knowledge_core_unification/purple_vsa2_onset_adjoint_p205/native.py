import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .adjoint import source_clock,population
from ziwago.cognition.language.speech_trace import source_clock_binding
from dataclasses import replace
from ziwago.cognition.language import scalable_events as se
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11117,11119)
def run(core,seed,arch,torch):
    import torch.nn.functional as F
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.spiking_language_loop.select_onset_code(arch)
    try:core.spiking_language_loop.validate_online_learning()
    except ValueError as e:assert str(e)=="Unsupported coincidence representation for local credit"
    else:raise AssertionError("training admission changed")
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
                tick_ids=tuple(int(f.tick_id) for f in out.zone_event_frames);credit=torch.randn(128,generator=rng);ev=bool(loop.last_spike_nonzero);x=a.detach().clone().requires_grad_();E=loop.mesh_vector_encoder.detach().clone().requires_grad_();T=loop.temporal_encoder.detach().clone().requires_grad_();rawE=E.detach();rawT=T.detach()
                if arch=='source-clock' and onset:
                    candidate,actual=source_clock(a,src,ff,spikes,tick_ids,rawE,rawT,credit);ref_raw=source_clock_binding.__wrapped__(tuple(replace(f,mesh_activity=x[i:i+1]) for i,f in enumerate(out.zone_event_frames)),E,T)
                else:
                    candidate,actual=population(a,src,ff,spikes,tick_ids,rawE,rawT,credit,loop.temporal_bins,arch=='unit-population' and onset);live=(src>=0).any(1);pop=torch.where(live[:,None],x,0.);vb=F.adaptive_avg_pool1d((pop@E).T[None],loop.temporal_bins)[0].T;ref_raw=vb.mean(0)@T
                    if arch=='unit-population' and onset:ref_raw=F.normalize(ref_raw,dim=0)
                ref_value=ref_raw/ref_raw.norm() if float(ref_raw.detach().norm())>1e-6 else ref_raw
                result=dict(arch=arch,prompt_sha=sha256(text.encode()).hexdigest(),ticks=n,onset=onset,eventful=ev,forward_max=float((candidate-native[384:512]).abs().max()),reference_forward_max=float((candidate-ref_value.detach()).abs().max()))
                if ev:
                    ref=torch.autograd.grad(ref_value@credit,(x,E,T),allow_unused=True);ref=tuple(q if q is not None else torch.zeros_like(v) for q,v in zip(ref,(x,E,T)));result.update(relative=[float((u-v).norm()/max(float(v.norm()),1e-8)) for u,v in zip(actual,ref)],absolute=[float((u-v).abs().max()) for u,v in zip(actual,ref)])
                else:assert not candidate.any()
                # Malformed real winner with no same-tick spike must refuse.
                if ev:
                    try:source_clock(a,src,ff,torch.zeros_like(spikes),tick_ids,rawE,rawT,credit)
                    except ValueError:pass
                    else:raise AssertionError('malformed same-tick winner')
                try:population(a,src,ff,spikes,tuple(reversed(tick_ids)),rawE,rawT,credit,loop.temporal_bins,False)
                except ValueError:pass
                else:raise AssertionError('malformed clock')
                rows.append(result);print(seed,arch,n,onset,result,flush=True)
    restore();eventful=[r for r in rows if r['eventful']];gate=bool(eventful) and all(r['forward_max']<1e-5 and r['reference_forward_max']<1e-5 and all(v<1e-4 or w<1e-6 for v,w in zip(r['relative'],r['absolute'])) for r in eventful);return dict(seed=seed,arch=arch,ticks=ticks,rows=rows,rollback=True,admission_still_refused=True,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    results=[]
    for arch in ('source-clock','unit-population'):
        torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:results.append(run(core,a.seed,arch,torch))
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='P205_forward_only_onset_adjoint',runtime=runtime,assets=ASSETS,seeds={str(a.seed):dict(seed=a.seed,results=results,gate=all(r['gate'] for r in results),ticks=sum(r['ticks'] for r in results))}),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()

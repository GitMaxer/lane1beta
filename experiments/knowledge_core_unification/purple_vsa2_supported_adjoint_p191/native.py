import argparse,json,random,copy
from hashlib import sha256
from pathlib import Path
import numpy as np
from .correction import corrected_encode,corrected_local
from ziwago.cognition.language import scalable_events as se
from ziwago.cognition.language.role_product import fit_product,_product
from ziwago.cognition.language.partner_trace import counterpart
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10961,10967)
def trial(core,seed,arch,torch):
    import torch.nn.functional as F
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def snap():return (core.export_runtime_state(),digest(),torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    def restore(b):
        x,p,t,n,r=b;core.load_runtime_state(x,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(t);np.random.set_state(n);random.setstate(r);assert digest()==p
    ticks=0
    def stim(t):return core.compute_stimulus_vec64(core.encode_text(t))
    def frames(x,n,onset):
        nonlocal ticks
        ff=[]
        for i in range(n):out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);ff.extend(out.zone_event_frames)
        ticks+=n;z=copy.copy(out);z.zone_event_frames=tuple(ff);z.language_onset=onset;return z
    B=snap();pairs=[]
    for a,b,verb in (('Alice','Bob','helped'),('Mara','Ellis','greeted')):
        q=[]
        for text in (f'{a} {verb} {b}.',f'{b} was {verb} by {a}.'):
            restore(B);out=frames(stim(text),8,True);f=core.spiking_language_loop.cortical_features(out);assert core.spiking_language_loop.last_spike_nonzero and float(f[:64].norm())>0;q.append(f[:64].clone())
        pairs.append(torch.stack(q))
    restore(B);loop=core.spiking_language_loop;loop.select_onset_code(arch);loop.role_basis=fit_product(torch.stack(pairs))
    if arch=='scene-continuity':loop.partner_gate=torch.zeros(129,dtype=torch.float64);loop.partner_gate[-1]=.5
    B=snap();rows=[];rng=torch.Generator().manual_seed(seed+50001)
    for n in (4,8):
        for onset in (True,False):
            restore(B);loop=core.spiking_language_loop;q=stim('Talia was called by Nora over the telephone.')
            if not onset:
                before=frames(stim('Nora called Talia by phone.'),4,True);f=loop.cortical_features(before);loop.last_features=f.clone()
                if arch=='scene-continuity':loop.partner_trace=counterpart(f[384:512]).clone()
            out=frames(q,n,onset);previous=loop.last_features[64:128].clone();partner=loop.partner_trace.clone() if arch=='scene-continuity' else None;native=loop.cortical_features(out);loop.last_features=native.clone();a,src,ff,spikes=se.packets(out.zone_event_frames)
            args=(a[None],src[None],ff[None],spikes[None],previous[None],torch.tensor([onset]));kw={'partner':partner[None]} if partner is not None else {};v,ev=se.encode(loop,*args,**kw);c,ce=corrected_encode(loop,*args,**kw);assert torch.equal(ev,ce)
            r=dict(arch=arch,ticks=n,onset=onset,eventful=bool(ev[0]),stock_forward_max=float((v[0]-native).abs().max()),corrected_forward_max=float((c[0]-native).abs().max()))
            if bool(ev[0]):
                credit=torch.zeros_like(native);credit[384:512]=torch.randn(128,generator=rng)
                x=a.detach().clone().requires_grad_();E=loop.mesh_vector_encoder.detach().clone().requires_grad_();T=loop.temporal_encoder.detach().clone().requires_grad_();live=(src>=0).any(1);pop=torch.where(live[:,None],x,0.);vb=F.adaptive_avg_pool1d((pop@E).T[None],loop.temporal_bins)[0].T
                if onset:
                    idx=src.long().clamp_min(0);mass=x.new_zeros(n,ff.shape[1]).scatter_add_(1,idx,x*(src>=0));field=F.adaptive_avg_pool1d((ff*mass[:,:,None]).flatten(1).T[None],loop.temporal_bins)[0].T.reshape(loop.temporal_bins,ff.shape[1],64);u=F.normalize(field.sum((0,1)),dim=0);raw=_product(u,loop.role_basis)
                else:raw=vb.mean(0)@T
                value=raw/raw.norm() if float(raw.detach().norm())>1e-6 else raw;loss=value@credit[384:512];ref=torch.autograd.grad(loss,(x,E,T),allow_unused=True);ref=tuple(r if r is not None else torch.zeros_like(q) for r,q in zip(ref,(x,E,T)))
                def calc(fn):
                    latent,rate,direct,binding=fn(loop,out.zone_event_frames,previous,onset,credit);vt=loop._temporal_bin_credit_to_ticks(latent@loop.temporal_encoder.T,len(a));dx=(vt@loop.mesh_vector_encoder.T+direct)*live[:,None];dE=pop.detach().T@vt+binding;dT=vb.detach().T@latent
                    errs=[float((actual-want).norm()/max(float(want.norm()),1e-8)) for actual,want in zip((dx,dE,dT),ref)];ab=[float((actual-want).abs().max()) for actual,want in zip((dx,dE,dT),ref)];return errs,ab
                p,pa=calc(se.local_credit);q,qa=calc(corrected_local);r.update(stock_relative=p,stock_abs=pa,corrected_relative=q,corrected_abs=qa)
            rows.append(r);print(seed,arch,n,onset,r,flush=True)
    restore(B);return dict(arch=arch,ticks=ticks,rows=rows)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    results=[]
    for arch in ('role-product','scene-continuity'):
        torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:results.append(trial(core,a.seed,arch,torch))
        finally:core.close()
    event=[r for b in results for r in b['rows'] if r['eventful']];gate=bool(event) and all(r['corrected_forward_max']<1e-4 and all(e<1e-4 or ae<1e-6 for e,ae in zip(r['corrected_relative'],r['corrected_abs'])) for r in event);a.out.write_text(json.dumps(dict(scope='P191_supported_adjoint',runtime=runtime,assets=ASSETS,seeds={str(a.seed):dict(seed=a.seed,results=results,gate=gate,ticks=sum(r['ticks'] for r in results))}),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()

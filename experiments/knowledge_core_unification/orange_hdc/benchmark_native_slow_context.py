import json,sys,time,math,dataclasses
from pathlib import Path
import numpy as np
import torch
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256
from native_slow_context import PassiveSlowContext
from legendre_context import exponentials
from affine_legendre_context import batch_steady,dc_decoder
from benchmark_legendre_context import metrics

def run(seed,enable,n=192):
    torch.manual_seed(seed);g=np.random.default_rng(seed)
    m=SparselyGatedCorticalMoE(2,32,8)
    for c in m.columns:
        c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1;c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
    chem=ExtendedChemistry();obs=PassiveSlowContext(m)if enable else None
    samples=[];hashes=[];est=[];times=[];prev=0.;spikes=0
    for tick in range(1,n+1):
        # External stimulation is deliberately controlled, chemistry uses actual preceding native activity.
        level=.4+.2*math.sin(2*math.pi*tick/48)+(0.2 if tick>=96 else 0)
        stress=.15+.1*math.sin(2*math.pi*tick/71)
        chem.update(spikes=prev,stress=stress,arousal=level,social=.3,threat=stress,damage=0.)
        x=torch.tensor(g.normal(level,0.2,8),dtype=torch.float32)
        ctx=dict(tick=tick,zone_atp=torch.ones(2),zone_ado=torch.zeros(2),p_release=1.,
                 da_phasic=.2+.1*math.sin(2*math.pi*tick/31),nmda_gain=chem.nmda_gain(),
                 is_sleep_tick=False,learning_enabled=True)
        kw=dict(organism_context=ctx,route_lock_ids=[0,1],learn=False,capture_mesh_eligibility=True)
        start=time.perf_counter();o=obs.step(x,**kw)if obs else m.step(x,**kw);times.append(time.perf_counter()-start)
        f=o.zone_event_frames[0];s=f.chemistry.plasticity_at(tick)
        assert s.nmda_gain==ctx['nmda_gain']and s.da_phasic==ctx['da_phasic']and f.tick_id==tick
        prev=float(f.spikes_by_zone.float().mean());spikes+=int(f.spikes_by_zone.count_nonzero())
        samples.append([s.nmda_gain,s.da_phasic]);hashes.append(data_sha256(m.export_state_dict()))
        if obs:
            est.append({str(lag):obs.read(lag).tolist()for lag in(8,16,24)if tick>lag})
    if obs:
        before=data_sha256(m.export_state_dict());state=obs.state.copy()
        try:obs.step(x,**kw)
        except ValueError:pass
        else:raise AssertionError('duplicate tick')
        assert data_sha256(m.export_state_dict())==before and np.array_equal(obs.state,state)
        obs.close()
    return dict(samples=samples,hashes=hashes,chemistry=vars(chem.l).copy(),estimates=est,times=times,spikes=spikes)
def compare(seed):
    a=run(seed,False);b=run(seed,True)
    assert a['samples']==b['samples'] and a['hashes']==b['hashes'] and a['chemistry']==b['chemistry'] and a['spikes']==b['spikes']
    x=np.array(a['samples']);ae,be=exponentials(8,32);m=batch_steady(x,ae,be);idx=np.arange(31,len(x));result={}
    for lag in(8,16,24):
        y=x[idx-lag];est=np.array([b['estimates'][i][str(lag)]for i in idx])
        e=np.einsum('tij,i->tj',m[idx],dc_decoder(ae,be,32,lag))
        mean=np.cumsum(x,axis=0)[idx]/(idx[:,None]+1)
        result[str(lag)]={name:{k:metrics(y[:,j:j+1],p[:,j:j+1])for k,p in [('native_observer',est),('exponential_dc',e),('prefix_mean',mean)]}for j,name in enumerate(('actual_nmda','actual_frame_da'))}
    return dict(seed=seed,ticks=len(x),exact_state_per_tick=len(x),spikes=a['spikes'],reference_s=sum(a['times']),observer_s=sum(b['times']),observer_state_bytes=8*2*8,
                exact_ring_bytes=32*2*8,metrics=result,samples=a['samples'],sha=a['hashes'],actual_chemistry=a['chemistry'])
if __name__=='__main__':
    torch.set_num_threads(1);out=[compare(seed)for seed in(9811,9813)]
    Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')

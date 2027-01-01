import json,sys,time,math,statistics
from pathlib import Path
import numpy as np
import torch
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256
from incremental_scalar_bundle import ScalarBundle

def trace(seed,n=256):
    torch.manual_seed(seed);g=np.random.default_rng(seed);m=SparselyGatedCorticalMoE(2,32,8)
    for c in m.columns:
        c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1;c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
    chem=ExtendedChemistry();prev=0.;signals=[];shas=[];spikes=0
    roles=tuple(vars(chem.l))+('observed_nmda','applied_da')
    for tick in range(1,n+1):
        level=.4+.2*math.sin(2*math.pi*tick/48)+(0.2 if tick>=128 else 0);stress=.15+.1*math.sin(2*math.pi*tick/71)
        chem.update(spikes=prev,stress=stress,arousal=level,social=.3,threat=stress,damage=0.)
        x=torch.tensor(g.normal(level,.2,8),dtype=torch.float32)
        ctx=dict(tick=tick,zone_atp=torch.ones(2),zone_ado=torch.zeros(2),p_release=1.,da_phasic=.2+.1*math.sin(2*math.pi*tick/31),
                 nmda_gain=chem.nmda_gain(),is_sleep_tick=False,learning_enabled=True)
        out=m.step(x,organism_context=ctx,route_lock_ids=[0,1],learn=False,capture_mesh_eligibility=True)
        f=out.zone_event_frames[0];sample=f.chemistry.plasticity_at(tick);assert sample.nmda_gain==ctx['nmda_gain']and f.tick_id==tick
        prev=float(f.spikes_by_zone.float().mean());spikes+=int(f.spikes_by_zone.count_nonzero())
        signals.append(list(vars(chem.l).values())+[sample.nmda_gain,sample.da_phasic]);shas.append(data_sha256(m.export_state_dict()))
    return roles,np.array(signals),shas,spikes

def run(seed):
    roles,x,shas,spikes=trace(seed);lo=np.zeros(len(roles));hi=np.full(len(roles),2.);lo[-2]=.1;hi[-1]=1.
    assert np.all((x>=lo)&(x<=hi))
    out=[]
    for d in(512,4096):
        for q in(64,256):
            levels=np.rint((x-lo)/(hi-lo)*q).astype(int);v=[tuple(map(int,row))for row in levels]
            for stateless in(False,True):
                b=ScalarBundle(roles,d,q,seed,v[0],stateless);delta=[];full=[];ch=0;coords=0;nonempty=0
                for i,l in enumerate(v[1:],1):
                    t=time.perf_counter();a,c=b.advance(i,l,b.pin);delta.append(time.perf_counter()-t)
                    ch+=a;coords+=c;nonempty+=bool(c)
                    t=time.perf_counter();ref=b.recompute(l);full.append(time.perf_counter()-t);assert np.array_equal(ref,b.trace)
                out.append(dict(d=d,q=q,stateless=stateless,actual_ticks=len(x),exact_transitions=len(v)-1,roles=len(roles),level_changes=ch,
                                changed_coordinate_updates=coords,nonempty_ticks=nonempty,full_coordinate_work=(len(v)-1)*len(roles)*d,
                                incremental_s=sum(delta),full_recompute_s=sum(full),persistent_bytes=b.persistent_bytes,logical_scalar_metadata_bytes=len(roles)*4))
    return dict(seed=seed,spikes=spikes,roles=list(roles),samples=x.tolist(),native_state_sha=shas,rows=out)
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]};p=Path(sys.argv[1])
    for seed in(12001,12003):
        out['rows'].append(run(seed));p.write_text(json.dumps(out,indent=2)+'\n')
    out['status']='complete';p.write_text(json.dumps(out,indent=2)+'\n')

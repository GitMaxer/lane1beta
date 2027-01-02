"""N9 stock event-admission chronology at every lesson, no intervention.

Same original teacher schedule and supported query modes, new independent
owners. Frozen disposable probes of the first decoder decision; normal
bounded recovery cap 0 vs 2 is the only requested continuation. No external
recovery delivery session, release_adaptation, idle/tonic/state edits.
"""
from contextlib import contextmanager,ExitStack
from pathlib import Path
import json,tempfile
import numpy as np
import torch
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_native_discriminative import study as n6
from experiments.knowledge_core_unification.goa_orange_native_ca3 import diagnostic as n7
from experiments.knowledge_core_unification.goa_orange_native_consistent import study as n8
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,scoped_native_readout
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.cortex.afferent_delivery import current_delivery

SOURCE='4d477f82ddfe4d124420e96aa91950d0c420a498'
N8_SOURCE='df7932da2da7a2373190ab4fb4a12a65224fc85e'
SEEDS=(13511,13513,13517)
MODES=('native','consistent')
CAPS=(0,2)


def arr(x):return n4.n2._array(x)
def raw(x):return arr(x).tolist()
def stat(x):
    a=arr(x)if isinstance(x,torch.Tensor)else np.asarray(0. if x is None else x)
    q=a.astype(np.float64);return dict(sha=n4.digest(a),shape=list(a.shape),nonzero=int(np.count_nonzero(a)),norm=float(np.linalg.norm(q)),minimum=float(q.min())if q.size else None,maximum=float(q.max())if q.size else None,mean=float(q.mean())if q.size else None)
def arg(a,kw,i,k):return a[i]if i<len(a)else kw.get(k)


def parent_physiology(owner):
    c=owner.chemistry;rows=[]
    for z,col in enumerate(owner.moe_cortex.columns):
        p=col.pyr;rows.append(dict(zone=z,theta=stat(p.theta),theta_base=stat(p.theta_base),fast_theta=stat(p.theta-p.theta_base),v_s=stat(p.v_s),v_d=stat(p.v_d),v_a=stat(p.v_a),refr=stat(p.refr),energy=stat(p.energy),ado=stat(p.ado_i),ca=stat(p.ca),down=stat(p.down_phase_mask),metabolic_gate=bool(p.enable_elif_metabolic_gate)))
    return dict(tick=int(c.tick),phase=str(c.phase),zone_atp=raw(c.zone_atp),zone_ado=raw(c.zone_ado),zone_load=raw(c.zone_load),process_s=float(c.process_s),global_chem={k:float(getattr(c.s,k))for k in ('ach','ne','da','ht','ado','lactate')if hasattr(c.s,k)},mesh_state=stat(owner.moe_cortex.synaptic_mesh.population_state),columns=rows)


@contextmanager
def observed_pipeline(owner):
    """Owner-local non-actuating exact native outputs across the entire clock."""
    soma=[];branches=[];mesh=[];features=[]
    with ExitStack()as stack:
        def put(obj,name,wrapper):
            had=name in obj.__dict__;previous=obj.__dict__.get(name);setattr(obj,name,wrapper);stack.callback(setattr,obj,name,previous)if had else stack.callback(delattr,obj,name)
        for z,col in enumerate(owner.moe_cortex.columns):
            p=col.pyr;old=p.step
            def pool(*a,_old=old,_p=p,_z=z,**kw):
                pre_refr=arr(_p.refr);pre_theta=arr(_p.theta);pre_base=arr(_p.theta_base);pre_energy=arr(_p.energy);pre_ado=arr(_p.ado_i);pre_down=arr(_p.down_phase_mask).astype(bool);pre_ca=arr(_p.ca)
                inputs={k:stat(arg(a,kw,i,k))for i,k in enumerate(('g_ampa','g_nmda','g_gaba','i_ext'))};out=_old(*a,**kw)
                spikes=arr(out.s);v=arr(out.v_s_pre_reset);theta=arr(out.theta_eff);down=arr(_p.down_phase_mask).astype(bool)if _p.enable_elif_metabolic_gate else np.zeros(spikes.shape,dtype=bool);eligible=(pre_refr<=0)&~down;finite=np.isfinite(v)&np.isfinite(theta)&np.isfinite(pre_refr)
                expected=(v>theta)&eligible&finite;valid=bool(np.all(finite)and np.array_equal(expected,spikes!=0));margin=v.astype(float)-theta.astype(float)
                soma.append(dict(tick=int(owner.chemistry.tick),cortical_tick=int(owner.moe_cortex.global_clock_tick),zone=_z,inputs=inputs,comparator_valid=valid,
                    pre_refr=pre_refr.tolist(),pre_theta=pre_theta.tolist(),pre_theta_base=pre_base.tolist(),pre_energy=pre_energy.tolist(),pre_ado=pre_ado.tolist(),pre_down=pre_down.tolist(),pre_ca=pre_ca.tolist(),post_refr=raw(_p.refr),post_down=down.tolist(),post_energy=raw(_p.energy),post_ado=raw(_p.ado_i),post_theta=raw(_p.theta),pre_reset=v.tolist(),theta_eff=theta.tolist(),margin=margin.tolist(),eligible=eligible.tolist(),spikes=spikes.tolist(),vd=stat(out.v_d),va=stat(out.v_a)))
                return out
            put(p,'step',pool);oldcol=col.step
            def branch(*a,_old=oldcol,_col=col,_z=z,**kw):
                out=_old(*a,**kw);d=_col.dendrite
                branches.append(dict(tick=int(owner.chemistry.tick),cortical_tick=int(owner.moe_cortex.global_clock_tick),zone=_z,branch_v=stat(d.branch_v),branch_act=stat(d._last_branch_act),spikes=raw(out.s)))
                return out
            put(col,'step',branch)
        m=owner.moe_cortex.synaptic_mesh;oldmesh=m.integrate
        def integrate(*a,**kw):
            assert current_delivery()is None,'experimental delivery unexpectedly active'
            s=arg(a,kw,0,'spikes_by_zone');w=arg(a,kw,1,'zone_weights');c=arg(a,kw,2,'chemistry');tick=arg(a,kw,3,'tick_id');prior=stat(m.population_state);out=oldmesh(*a,**kw)
            assert int(out.tick_id)==tick
            mesh.append(dict(tick=tick,spikes=raw(s),zone_weights=raw(w),chemistry=None if c is None else dict(tick=c.tick_id,phase=c.phase,zone_state=raw(c.zone_state),global_state=dict(c.global_state)),prior_population=prior,activity=raw(out.activity),proposal=raw(out.winner_zone),final=raw(out.final_source),local_gain=raw(out.local_chemical_gain),ne_gain=raw(out.ne_surprise_gain_by_zone),release=float(out.global_release_gain),retention=float(out.recurrent_retention),telemetry=dict(out.telemetry)))
            return out
        put(m,'integrate',integrate)
        loop=owner.spiking_language_loop;oldfeat=loop.cortical_features
        def cortical(out,*a,**kw):
            r=oldfeat(out,*a,**kw);frames=tuple(out.zone_event_frames)
            assert frames and all(isinstance(f.mesh_final_source,torch.Tensor)for f in frames)
            final=[int(torch.count_nonzero(f.mesh_final_source>=0))for f in frames]
            assert bool(any(final))==bool(loop.last_spike_nonzero),'native final source gate mismatch'
            features.append(dict(ticks=[int(f.tick_id)for f in frames],zone_spikes=[int(torch.count_nonzero(f.spikes_by_zone))for f in frames],proposal=[int(torch.count_nonzero(f.mesh_winner_zones>=0))for f in frames],final=final,
                recurrent=[int(torch.count_nonzero(f.mesh_final_source==-2))for f in frames],event=bool(loop.last_spike_nonzero),feature=stat(r),gated_population=stat(loop.last_mesh_population_ticks),recovery=dict(getattr(out,'dwell_telemetry',{})or{})))
            return r
        put(loop,'cortical_features',cortical)
        yield soma,branches,mesh,features


def validate_pipeline(soma,branches,mesh,features):
    by={(r['tick'],r['zone']):r for r in soma};bb={(r['tick'],r['zone']):r for r in branches};mm={r['tick']:r for r in mesh}
    assert len(by)==len(soma)and len(bb)==len(branches)and len(mm)==len(mesh)and by.keys()==bb.keys()
    for k,r in by.items():
        assert r['comparator_valid']and r['cortical_tick']==r['tick'];b=bb[k];assert r['spikes']==b['spikes']==mm[k[0]]['spikes'][k[1]],'pyramidal/column/mesh actual source mismatch'
    for r in features:
        for i,t in enumerate(r['ticks']):
            m=mm[t];assert int(np.count_nonzero(m['spikes']))==r['zone_spikes'][i]and int(np.count_nonzero(np.asarray(m['proposal'])>=0))==r['proposal'][i]and int(np.count_nonzero(np.asarray(m['final'])>=0))==r['final'][i]
    return dict(comparator_rows=len(soma),active_source_exact=len(by),mesh_ticks=len(mesh),token_gate_rows=len(features))


def read(owner,key,mapping,mode,cap):
    assert cap in CAPS;before=capture_native_checkpoint(owner);rng=n4.n2._pin_rng();weight=n4.fixture.weight_sha(owner);parent=parent_physiology(owner);trace=Trace.empty()
    with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
        with owner.evaluation_context(strict_content=True):
            with observed_pipeline(owner)as(soma,branches,mesh,features),n4.observed_distribution(owner)as scores:
                x=owner.compute_stimulus_vec64(list(key));q,poles,_=owner._prepare_language_query(n4.baseline.prompt(key),x,fast=True,hippocampal_learning_override=False,query_preparation_mode=mode);q=owner._decoder_query(q,poles)
                # Same official single-path native beam for both arms. One
                # natural decision only, no teacher, no invented completion.
                out=owner._synthesize_neural_beam_search(q,torch.zeros_like(q),(0,0),max_tokens=1,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=cap)
                assert len(out)==1 and len(scores)==1 and len(features)==1;beam=out[0];r=dict(prompt=n4.baseline.prompt(key),target=n4.baseline.target(key,mapping),mode=mode,cap=cap,raw_sha=n4.digest(x),query_sha=n4.digest(q),tokens=list(map(int,beam['out_ids'])),finish=beam['finish_reason'],completion_success=bool(beam['completion_success']),scores=scores,pre=parent,physical=trace.physical,soma=soma,branches=branches,mesh=mesh,features=features,actual_ticks=len(mesh),beam_ticks_after=int(owner.chemistry.tick)-before.tick)
    assert capture_native_checkpoint(owner)==before and n4.n2._pin_rng()==rng and n4.fixture.weight_sha(owner)==weight and parent_physiology(owner)==parent
    n4.baseline._check_trace(trace);r['validation']=validate_pipeline(soma,branches,mesh,features)
    assert [m['tick']for m in mesh]==list(range(before.tick+1,before.tick+1+len(mesh)))
    assert scores[0]['event']==features[0]['event']
    return r


def train(owner,key,mapping,wave,stage,mode):
    start=int(owner.chemistry.tick);pre=parent_physiology(owner)
    with observed_pipeline(owner)as(soma,branches,mesh,features):r=n8.train(owner,key,mapping,wave,stage,mode)
    validation=validate_pipeline(soma,branches,mesh,features);assert len(mesh)==r['ticks']and [m['tick']for m in mesh]==list(range(start+1,start+1+len(mesh)))
    return dict(row=r,pre=pre,post=parent_physiology(owner),soma=soma,branches=branches,mesh=mesh,features=features,validation=validation)


def run_owner(seed,mode,root):
    owner=n4.setup(seed,root);mapping=n4.mapping_for(seed);ticks=0;training=[];stages={}
    try:
        initial=capture_native_checkpoint(owner);weight=n4.fixture.weight_sha(owner)
        lessons=list(n6.schedule(seed))
        for j in range(11):
            if j:
                w,stage,key=lessons[j-1];assert w==j;t=train(owner,key,mapping,w,stage,mode);training.append(t);ticks+=t['row']['ticks']
            frozen=capture_native_checkpoint(owner);state=parent_physiology(owner);w=n4.fixture.weight_sha(owner);rows=[]
            for k in n4.baseline.A_TRAIN:
                for cap in CAPS:
                    r=read(owner,k,mapping,mode,cap);rows.append(r);ticks+=r['actual_ticks']
            assert capture_native_checkpoint(owner)==frozen and n4.fixture.weight_sha(owner)==w and parent_physiology(owner)==state
            stages[str(j)]=dict(parent=frozen.state['runtime_sha256'],weight=w,physiology=state,rows=rows)
        return dict(seed=seed,mode=mode,mapping=mapping,initial_parent=initial.state['runtime_sha256'],initial_weight=weight,training=training,stages=stages,physical_ticks=ticks)
    finally:owner.close()


def run(seed,mode):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:r=run_owner(seed,mode,n4._root(td))
    return dict(source=SOURCE,n8_source=N8_SOURCE,rows=[r],physical_ticks=r['physical_ticks'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args();print(json.dumps(run(a.seed,a.mode),allow_nan=False))

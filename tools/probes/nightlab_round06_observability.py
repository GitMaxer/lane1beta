"""Read-only native mass-pooling and role-gate observability on disposable CPU.

No G3, training, architecture edit, or full production language claims.
Fixed routes and common controlled drives preserve the Round05 physical fixture.
The active role trace is an externally supplied annotation, as in the existing
trainer capture adapter; the isolated gate arms are not a prompt parser.
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
from ziwago.cognition.language.role_vsa import (role_trace, operator_sha256,
                                                  bundle_roles, unbind_role)
from ziwago.cognition.language.speech_trace import grounded_zone_trace
from ziwago.cognition.language.trace_capture import validate_zonal_destination_support
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.trainer_handoff import data_sha256


def _norm(x):
    return float(x.double().norm())


def _rank(x, *, floor=1e-6):
    s=torch.linalg.svdvals(x.double())
    # Absolute floor relative to matrix max singular value, plus roundoff guard.
    tol=max(floor, float(s[0])*1e-7) if s.numel() else floor
    return dict(shape=list(x.shape),rank=int((s>tol).sum()),threshold=tol,
                singular_values=s.tolist())


def _mass_oracle(frames, bins, width):
    """Independent explicit adaptive average weights and destination summation.

    Shape T*Z, not hypothetical zone-specific drives. The conditional matrix
    freezes physical afferents, actual timing, and readout history.
    """
    t=len(frames); z=frames[0].zone_afferents.shape[0]
    alpha=torch.zeros(t,dtype=torch.float64)
    for k in range(bins):
        start=k*t//bins; end=math.ceil((k+1)*t/bins)
        alpha[start:end]+=1./(end-start)
    mass=torch.zeros(t,z,dtype=torch.float64)
    U=torch.zeros(width,t*z,dtype=torch.float64)
    contrast=[]
    for i,f in enumerate(frames):
        for p,(source,activity) in enumerate(zip(f.mesh_final_source[0].tolist(),
                                                 f.mesh_activity[0].tolist(),strict=True)):
            if source>=0:
                mass[i,source]+=activity
        for j in range(z):
            U[:,i*z+j]=alpha[i]*f.zone_afferents[j,0].double()
        real=tuple(sorted(f.active_zone_ids))
        for j in real[1:]:
            a=torch.zeros(t*z,dtype=torch.float64)
            a[i*z+real[0]]=1; a[i*z+j]=-1
            contrast.append(a)
    A=U
    v=A@mass.flatten()
    field=grounded_zone_trace(frames,n_zones=z,width=width,bins=bins)
    oracle_error=_norm(v-field.sum((0,1)))
    torch.testing.assert_close(v,field.sum((0,1)).double(),atol=2e-5,rtol=2e-6)
    if _norm(v)<=1e-12:
        return dict(eventful=False,alpha=alpha.tolist(),mass=mass.tolist(),
                    raw_oracle_error=oracle_error,raw_rank=_rank(A))
    u=v/v.norm()
    J=(torch.eye(width,dtype=torch.float64)-u[:,None]*u[None,:])@A/v.norm()
    C=torch.stack(contrast,dim=1) if contrast else A.new_zeros(t*z,0)
    # Independent finite differences on an actual nonnegative two-zone mass
    # pair, when both sources actually won. This is not a physiological arm.
    fd=[]
    for i in range(t):
        m0,m1=mass[i,:2].tolist()
        if min(m0,m1)>0:
            d=torch.zeros(t*z,dtype=torch.float64)
            d[i*z]=1; d[i*z+1]=-1
            h=min(m0,m1)*.25
            plus=F.normalize(A@(mass.flatten()+h*d),dim=0)
            minus=F.normalize(A@(mass.flatten()-h*d),dim=0)
            fd.append(dict(tick=frames[i].tick_id,radius=h,
                observed_direction_norm=_norm((plus-minus)/(2*h)),
                derivative_error=_norm((plus-minus)/(2*h)-J@d)))
    # Restrict to actual *exposed* coordinates; no inactive fake directions.
    exposed=[i*z+j for i,f in enumerate(frames) for j in sorted(f.active_zone_ids)]
    fresh=[i*z+j for i in range(t) for j in range(z) if mass[i,j]>0]
    # Contrast across exposed time totals without changing global mass.
    temporal=[]
    for i in range(1,t):
        d=torch.zeros(t*z,dtype=torch.float64)
        d[0]=1; d[i*z]=-1;temporal.append(d)
    R=torch.stack(temporal,dim=1) if temporal else A.new_zeros(t*z,0)
    return dict(eventful=True,alpha=alpha.tolist(),mass=mass.tolist(),
        raw_oracle_error=oracle_error,raw_rank=_rank(A[:,exposed]),
        normalized_rank=_rank(J[:,exposed]),fresh_normalized_rank=_rank(J[:,fresh]),
        contrast_rank=_rank(J@C),contrast_raw_norm=_norm(A@C),
        contrast_normalized_norm=_norm(J@C),temporal_rank=_rank(J@R),
        radial_error=_norm(J@mass.flatten()),finite_difference_zone_swap=fd,
        u=u,raw=v)


def _small_encoder(seed):
    # The full GPT2 text assets are not present in the checkout. Use the actual
    # native encoder implementation, 8x256/5 active, with explicit base IDs.
    with TemporaryDirectory() as d:
        path=Path(d)/'vocab.json'; merges=Path(d)/'merges.txt'
        path.write_text(json.dumps({f'fixture_{i}':i for i in range(32)}))
        merges.write_text('#version: 0.2\n')
        return CompositionalVSABPEEncoder(str(path),str(merges),n_base=32,seed=seed)


def _role_arms(seed):
    encoder=_small_encoder(seed)
    roles=('AGENT','ACTION','RECIPIENT','OBJECT')
    code={r:encoder.encode_token_id(3+i).reshape(8,256) for i,r in enumerate(roles)}
    swapped=dict(code);swapped['AGENT'],swapped['OBJECT']=code['OBJECT'],code['AGENT']
    a=role_trace(code,'AGENT')
    b=role_trace(swapped,'AGENT')
    # This gate-only control is an admissible sparse tensor, NOT a real token
    # or role operator result. It exposes the exact sum-over-eight kernel.
    block_swap=a.roll(1,0)
    if torch.equal(a,block_swap):
        raise AssertionError('degenerate block permutation fixture')
    assert torch.equal(a.sum(0),block_swap.sum(0))
    return dict(none=None,agent=a,swapped_agent=b,block_swap=block_swap),dict(
        operator_sha256=operator_sha256(),actual_token_ids={r:3+i for i,r in enumerate(roles)},
        agent_cleanup_exact=torch.equal(a,code['AGENT']),
        swapped_cleanup_exact=torch.equal(b,code['OBJECT']),
        sparse_code_distance=_norm(a-b),sum_bin_distance=_norm(a.sum(0)-b.sum(0)),
        block_swap_code_distance=_norm(a-block_swap))


def _arm(core,anchor,trace,*,persistent=False,changed_input=False):
    digest=data_sha256(anchor)
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==digest
    loop=core.spiking_language_loop
    trace_sha=data_sha256(trace)
    rows=[]
    try:
        drives=controlled_inputs(2)
        if changed_input:
            drives=(drives[0].clone()+torch.linspace(-.04,.04,64),drives[1])
        for pos,x in enumerate(drives):
            before=loop.last_features.detach().clone()
            out=core.life.present(core,x,plastic_override=False,
                hippocampal_learning_override=False,route_lock_ids=[0,1])
            out.language_onset=pos==0
            validate_zonal_destination_support(loop,out)
            frames=out.zone_event_frames
            geom=_mass_oracle(frames,loop.temporal_bins,64)
            uses_trace=trace is not None and (pos==0 or persistent)
            loop._active_role_aligned_trace=trace if uses_trace else None
            try:
                score=loop.predict(out,loop.token_ids).detach().clone()
            finally:
                loop._active_role_aligned_trace=None
            feature=loop.last_features.detach().clone()
            events=bool(loop.last_spike_nonzero)
            read=loop.decoder_input(feature)
            torch.testing.assert_close(score,(read.to(loop.w_projector)@loop.w_projector).to(score),
                                       rtol=0,atol=0)
            role_oracle=None
            if geom['eventful'] and events:
                u=geom.pop('u');geom.pop('raw')
                torch.testing.assert_close(feature[:64].double(),u*(.25 if uses_trace else 1),
                                           atol=2e-6,rtol=2e-6)
                prior=torch.zeros_like(u) if pos==0 else before[64:128].double()
                history=F.normalize(u+prior.roll(1),dim=0)
                torch.testing.assert_close(feature[64:128].double(),
                                           history*(.25 if uses_trace else 1),atol=2e-6,rtol=2e-6)
                if not uses_trace:
                    basis=loop.mesh_vector_encoder.double().reshape(-1,128,loop.mesh_vector_dim).sum(0)
                    expected_binding=F.normalize((torch.cat((u,prior))@basis).square(),dim=0)
                    torch.testing.assert_close(feature[128:384].double(),expected_binding,
                                               atol=2e-6,rtol=2e-6)
                if uses_trace:
                    support=loop.last_mesh_vector_bins.double().abs().mean(0)
                    sums=trace.double().sum(0)
                    v=support*sums
                    expected=F.normalize(v,dim=0) if _norm(v)>1e-6 else torch.zeros_like(v)
                    torch.testing.assert_close(feature[128:384].double(),expected,atol=2e-6,rtol=2e-6)
                    # derivative rank wrt aggregate bin amplitudes conditional
                    # on support; full 2048 map also has sum-block kernel.
                    if _norm(v)>1e-6:
                        r=(torch.eye(256,dtype=torch.float64)-expected[:,None]*expected[None,:])@torch.diag(support)/v.norm()
                        rank=_rank(r)
                    else:
                        rank=None
                    role_oracle=dict(error=_norm(feature[128:384]-expected),
                        support_nonzeros=int(support.count_nonzero()),
                        supported_trace_nonzeros=int(v.count_nonzero()),
                        aggregate_conditional_rank=rank,
                        ambient_full_role_nullity=(2048-rank['rank'] if rank is not None else None),
                        sum_block_kernel_dimension=7*256,
                        binding_norm=_norm(expected))
            elif geom['eventful']:
                geom.pop('u');geom.pop('raw')
            rows.append(dict(position=pos,feature=feature,score=score,read=read,
                geometry=geom,eventful=events,role_oracle=role_oracle,
                physical_sha=data_sha256(tuple((f.spikes_by_zone,f.mesh_final_source,
                    f.mesh_activity,f.zone_afferents,f.tick_id) for f in frames)),
                shared_drive_exact=all(torch.equal(f.zone_afferents[0],f.zone_afferents[1]) for f in frames),
                ticks=[f.tick_id for f in frames]))
        assert data_sha256(trace)==trace_sha
        return dict(rows=rows,runtime=data_sha256(core.export_runtime_state()),
                    actual_ticks=sum(len(r['ticks']) for r in rows))
    finally:
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==digest


def study(seed,capacitance):
    core=fixture(seed,capacitance=capacitance,ff_strength=2.,dwell=6)
    anchor=core.export_runtime_state()
    roles,receipt=_role_arms(seed)
    arms={k:_arm(core,anchor,v) for k,v in roles.items()}
    arms['agent_persistent']=_arm(core,anchor,roles['agent'],persistent=True)
    arms['swapped_persistent']=_arm(core,anchor,roles['swapped_agent'],persistent=True)
    arms['changed_input']=_arm(core,anchor,None,changed_input=True)
    repeated=_arm(core,anchor,None)
    assert data_sha256(repeated)==data_sha256(arms['none'])
    paired=[]
    for l,r in (('agent','swapped_agent'),('agent','block_swap'),
                ('agent_persistent','swapped_persistent'),('none','agent'),
                ('none','changed_input')):
        rows=[]
        for a,b in zip(arms[l]['rows'],arms[r]['rows'],strict=True):
            d=a['feature']-b['feature']
            rows.append(dict(position=a['position'],physical_equal=a['physical_sha']==b['physical_sha'],
                feature_distance=_norm(d),block_distances=[_norm(d[i:j]) for i,j in
                 ((0,64),(64,128),(128,384),(384,512),(512,516))],
                score_distance=_norm(a['score']-b['score']),
                exact_feature_equal=torch.equal(a['feature'],b['feature']),
                exact_score_equal=torch.equal(a['score'],b['score']),
                paired_opposite_target_margin_upper_bound_if_unit_columns=_norm(a['read']-b['read'])))
        paired.append(dict(left=l,right=r,rows=rows))
    # Preserve full receipt hashes but keep only bounded numeric summaries.
    def summary(a):
        return dict(runtime=a['runtime'],rows=[{k:v for k,v in r.items() if k not in ('feature','score','read')}
                   |dict(feature_sha=data_sha256(r['feature']),score_sha=data_sha256(r['score']),
                         raw_argmax=int(r['score'].argmax()) if r['eventful'] else None)
                   for r in a['rows']])
    return dict(seed=seed,capacitance=capacitance,anchor_sha=data_sha256(anchor),
        restored_sha=data_sha256(core.export_runtime_state()),repeat_exact=True,
        roles=receipt,arms={k:summary(v) for k,v in arms.items()},comparisons=paired,
        actual_physical_ticks=sum(a['actual_ticks'] for a in arms.values())+repeated['actual_ticks'],
        release_permitted=False,
        trainer_or_architecture_change=False)



def role_cleanup_study(seed):
    """Actual operator study; all 24 permutations of 8 disjoint base groups."""
    encoder=_small_encoder(seed)
    roles=('AGENT','ACTION','RECIPIENT','OBJECT')
    codes=[encoder.encode_token_id(i).reshape(8,256) for i in range(32)]
    counts={r:dict(cases=0,exact=0,nonpositive_margin=0,min_margin=None) for r in roles}
    for start in range(0,32,4):
        for ids in permutations(range(start,start+4)):
            data=dict(zip(roles,(codes[i] for i in ids),strict=True))
            bundle=bundle_roles(data)
            for i,r in enumerate(roles):
                unbound=unbind_role(bundle,r)
                # Independent candidate score by explicit bipolar products.
                scores=[float((unbound*(2*data[k]-1)).sum()) for k in roles]
                margin=scores[i]-max(s for j,s in enumerate(scores) if j!=i)
                c=counts[r];c['cases']+=1
                c['exact']+=int(torch.equal(role_trace(data,r),data[r]))
                c['nonpositive_margin']+=int(margin<=0)
                c['min_margin']=margin if c['min_margin'] is None else min(c['min_margin'],margin)
    return dict(seed=seed,cases=sum(c['cases'] for c in counts.values()),
                exact=sum(c['exact'] for c in counts.values()),
                minimum_margin=min(c['min_margin'] for c in counts.values()),by_role=counts)


def silent_study():
    core=fixture(19,capacitance=1e6,ff_strength=0.,dwell=6)
    anchor=core.export_runtime_state()
    roles,_=_role_arms(19)
    a=_arm(core,anchor,None)
    b=_arm(core,anchor,roles['agent'])
    rows=[]
    for r,s in zip(a['rows'],b['rows'],strict=True):
        rows.append(dict(position=r['position'],physical_equal=r['physical_sha']==s['physical_sha'],
            no_role_eventful=r['eventful'],role_eventful=s['eventful'],
            role_feature_nnz=int(s['feature'].count_nonzero()),
            role_score_nnz=int(s['score'].count_nonzero()),
            feature_equal=torch.equal(r['feature'],s['feature']),
            score_equal=torch.equal(r['score'],s['score'])))
    return dict(anchor_sha=data_sha256(anchor),restored_sha=data_sha256(core.export_runtime_state()),
                actual_physical_ticks=a['actual_ticks']+b['actual_ticks'],rows=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=dict(experiment='conditional observability / actual tiny native events',
             studies=[study(19,2.),study(73,1.)],
             role_cleanup=[role_cleanup_study(19),role_cleanup_study(73)],
             silent_control=silent_study())
    Path(args.output).write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

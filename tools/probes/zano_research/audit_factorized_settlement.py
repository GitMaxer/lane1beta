"""Wave42: independently requalified endpoint and captured Mesh -> real SLL -> Mesh settlement.

This is a held-input CPU fixture, not a live integrated clock, a trainer run,
or a claim of useful generation. No apical/router receiver histories are
fabricated: active receiver IDs are empty. The genuine native Mesh integration,
SLL prediction/credit and Mesh.learn are used with externally recorded fixture
chemistry. We compare all owner fields, all decoder tensors/counters and actual
normalized accepted weights, not a synthetic update formula.
"""
from dataclasses import fields,replace
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import torch
from .held_mesh_replay import Epoch
from .held_mesh_replay import HeldInput,replay
from .native_factorized_dynamics import factorized_replay
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot,ZoneEventFrame
from ziwago.cortex.spiking_language import SpikingLanguageLoop


def same(x,y):
    if torch.is_tensor(x):
        assert torch.is_tensor(y) and x.dtype==y.dtype and x.shape==y.shape
        # Exact byte equality including signed zero.
        assert torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    elif isinstance(x,torch.Generator):
        same(x.get_state(),y.get_state())
    elif type(x) is dict:
        assert set(x)==set(y)
        for k in x:same(x[k],y[k])
    elif type(x) in (tuple,list):
        assert type(x)==type(y) and len(x)==len(y)
        for a,b in zip(x,y):same(a,b)
    else:
        assert x==y,(x,y)


def assert_owner(a,b):
    same(vars(a),vars(b))


def assert_frames(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        for f in fields(x):same(getattr(x,f.name),getattr(y,f.name))


def fixture(seed,n):
    rng=torch.Generator().manual_seed(seed+223)
    owner=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
    owner.population_state.copy_(torch.rand(1,n,generator=rng)*1.9)
    owner.eligibility.copy_(torch.rand(owner.eligibility.shape,generator=rng)*2)
    owner.recurrent_eligibility.copy_(torch.rand(owner.recurrent_eligibility.shape,generator=rng)*2)
    # Dense; silent (including eventless recurrent residue); different dense;
    # then low-density. Every epoch boundary gets a native integrate.
    inputs=[]
    for i,ach in enumerate((.5,2.,0.,1.)):
        x=torch.rand(2,1,n,generator=rng)
        spikes=(x*.1+.9) if i in (0,2) else torch.zeros_like(x) if i==1 else x*(x>.8)
        chem=torch.tensor([[1.,0.,0.],[.9,.05,0.]])
        if i==2:chem[0,0]=.8
        inputs.append(HeldInput(Epoch(i*32,(i+1)*32),spikes,torch.tensor([1.,.85]),
                                chem,ach,2. if i in (0,2) else 1.))
    # Nonplastic observations between plastic ticks, including both sides
    # of each real held physical event boundary.
    mask=frozenset(t for t in range(128) if t%5 in (0,2) or t%32 in (0,31))
    return owner,inputs,mask


def make_out(replayed,inputs):
    result=[]
    for f in replayed.frames:
        h=next(h for h in inputs if h.epoch.start<=f.tick_id<h.epoch.end)
        # Nonconstant signed phasic DA and bounded NMDA are explicitly
        # recorded in the learning sample, never inferred from cached activity.
        g={"ach":h.ach,"p_release":h.p_release,
           "da_phasic":(-.2,.3,.7)[f.tick_id%3],
           "nmda_gain":(.5,1.0,1.8,1.2)[f.tick_id%4]}
        result.append(ZoneEventFrame(f.tick_id,(),h.zone_weights.clone(),h.spikes.clone(),
            chemistry=MeshChemicalSnapshot(f.tick_id,"awake",g,h.zone_state.clone()),
            mesh_activity=f.activity,mesh_winner_zones=f.winner_zone,
            mesh_final_source=f.final_source,mesh_zonal_eligibility=f.zonal_eligibility,
            mesh_recurrent_eligibility=f.recurrent_eligibility))
    return SimpleNamespace(zone_event_frames=tuple(result),mesh_activity=result[-1].mesh_activity,
                           active_expert_ids=[],gating_weights=inputs[-1].zone_weights.clone())


def decoder(owner,seed):
    # Explicitly isolate the SLL -> Mesh boundary. No native column trace,
    # router receipt, G3 checkpoint, trainer or ATP debit is claimed here.
    cortex=SimpleNamespace(n_columns=owner.n_zones,neurons_per_column=owner.n_population,
                           synaptic_mesh=owner,columns=[],integrated_clock_enabled=True)
    loop=SpikingLanguageLoop(cortex,seed=seed,learning_rate=.13,collect_telemetry=True)
    loop.ensure_tokens([11,13,17,19,23,29,31])
    return loop


def decoder_fields(loop):
    return {k:v for k,v in vars(loop).items() if k!="moe_cortex"}


def settle(r,inputs,seed,mask):
    loop=decoder(r.owner,seed)
    out=make_out(r,inputs)
    before=deepcopy(r.owner)
    scores=loop.predict(out,loop.token_ids).detach().clone()
    with patch.object(r.owner,"learn",wraps=r.owner.learn) as call:
        result=loop.learn(out,13,loop.token_ids,task_modulation=.78)
        assert call.call_count==1 and result["updated"] and result["mesh_update_norm"]>0
        args,kw=call.call_args
        credit=args[0].detach().clone()
        samples=kw["plasticity_by_tick"]
        assert [x.tick_id for x in samples]==sorted(mask)
        assert len(kw["eligibility_by_tick"])==len(kw["recurrent_eligibility_by_tick"])==len(mask)
        for frame,z,e,s in zip((f for f in out.zone_event_frames if f.tick_id in mask),
            kw["eligibility_by_tick"],kw["recurrent_eligibility_by_tick"],samples):
            assert z is frame.mesh_zonal_eligibility and e is frame.mesh_recurrent_eligibility
            assert s==frame.chemistry.plasticity_at(frame.tick_id)
        eventless=[i for i,f in enumerate(out.zone_event_frames) if f.tick_id in mask
                   and not bool((f.mesh_final_source>=0).any())]
        positions=[i for i,t in enumerate(sorted(mask)) if t in eventless]
        assert positions and torch.count_nonzero(credit[positions])==0
        nonzero=credit[credit.abs().sum(dim=-1)>0]
        assert len(nonzero)>1 and not torch.equal(nonzero,nonzero[0].expand_as(nonzero))
        exact_receipt={k:v for k,v in kw.items() if k not in ("eligibility_by_tick","recurrent_eligibility_by_tick")}
    assert r.owner.total_updates==before.total_updates+1
    assert_owner_nonlearning(before,r.owner)
    l1={}
    for name in ("zone_connection_weights","recurrent_connection_weights"):
        x,y=getattr(before,name),getattr(r.owner,name)
        same(x>0,y>0)
        torch.testing.assert_close(y.sum(dim=-1),torch.ones_like(y[...,0]),rtol=0.,atol=2e-7)
        l1[name]=float((x-y).abs().sum())
    assert l1["zone_connection_weights"]>0
    # Receipt one-use, before any mutation.
    after=deepcopy(r.owner);dec_after=deepcopy(decoder_fields(loop))
    try:
        loop.learn(out,13,loop.token_ids)
        raise AssertionError("consumed SLL receipt reused")
    except ValueError as exc:
        assert "consumed" in str(exc)
    assert_owner(after,r.owner);same(dec_after,decoder_fields(loop))
    return loop,scores,result,credit,exact_receipt,l1,len(positions)


def assert_owner_nonlearning(a,b):
    changed={"zone_connection_weights","recurrent_connection_weights","total_updates","last_update_norm"}
    same({k:v for k,v in vars(a).items() if k not in changed},
         {k:v for k,v in vars(b).items() if k not in changed})


def payload(frames):
    seen={}
    for frame in frames:
        for f in fields(frame):
            t=getattr(frame,f.name)
            if torch.is_tensor(t):
                storage=t.untyped_storage()
                assert storage.data_ptr() not in seen,(frame.tick_id,f.name)
                seen[storage.data_ptr()]=storage.nbytes()
    return sum(seen.values()),len(seen)


def audit():
    torch.set_num_threads(1)
    rows=[]
    for seed,width in ((17,8),(29,32),(53,128)):
        owner,inputs,mask=fixture(seed,width)
        untouched=deepcopy(owner)
        endpoint=replay(owner,inputs,enabled=False)
        endpoint_fast=factorized_replay(owner,inputs,fixed_witness=True)
        assert_owner(endpoint.owner,endpoint_fast.owner)
        modes=("full","always","factorized")
        def execute(mode):
            if mode=="factorized":
                return factorized_replay(owner,inputs,fixed_witness=True,capture=True,capture_ticks=mask)
            return replay(owner,inputs,enabled=mode=="always",capture=True,capture_ticks=mask)
        # Discard one warmup per arm before measuring, avoiding first-ever
        # native SLL/Torch initialization in only the Full control.
        for mode in modes:
            settle(execute(mode),inputs,seed,mask)
        samples={mode:[] for mode in modes}
        for rep in range(3):
            outputs={}
            order=modes[rep:]+modes[:rep]
            for mode in order:
                t=perf_counter_ns()
                r=execute(mode)
                settle_t=perf_counter_ns()
                settled=settle(r,inputs,seed,mask)
                samples[mode].append((settle_t-t,perf_counter_ns()-t))
                outputs[mode]=(r,settled)
            a,sa=outputs["full"]
            for mode in modes[1:]:
                b,sb=outputs[mode]
                assert_frames(a.frames,b.frames);assert_owner(a.owner,b.owner)
                same(decoder_fields(sa[0]),decoder_fields(sb[0]))
                same(sa[1:],sb[1:])
                assert payload(a.frames)==payload(b.frames)
            assert_owner(owner,untouched)
        b,sb=outputs["factorized"]
        assert b.trace_only_ticks>0 and b.native_calls+b.factorized_calls+b.trace_only_ticks==128
        # Bad tick provenance on an unscored presentation must fail
        # before either decoder or physical owner is changed.
        rejected=factorized_replay(owner,inputs,fixed_witness=True,capture=True,capture_ticks=mask)
        loop=decoder(rejected.owner,seed);out=make_out(rejected,inputs)
        before=deepcopy(rejected.owner);dec_before=deepcopy(decoder_fields(loop))
        out.zone_event_frames=out.zone_event_frames[:-1]+(replace(out.zone_event_frames[-1], chemistry=deepcopy(out.zone_event_frames[0].chemistry)),)
        try:
            loop.learn(out,13,loop.token_ids)
            raise AssertionError("misaligned chemistry accepted")
        except ValueError as exc:
            assert "tick" in str(exc)
        assert_owner(before,rejected.owner);same(dec_before,decoder_fields(loop))
        assert_owner(owner,untouched)
        # No-eligibility observation: readout may learn, Mesh must not.
        no_credit=factorized_replay(owner,inputs,fixed_witness=True,capture=True,capture_ticks=frozenset())
        no_before=deepcopy(no_credit.owner);loop=decoder(no_credit.owner,seed)
        out=make_out(no_credit,inputs)
        loop.predict(out,loop.token_ids)
        res=loop.learn(out,13,loop.token_ids)
        assert res["updated"] and res["mesh_update_norm"]==0 and res["mesh_credit_event_ticks"]==0
        assert_owner(no_before,no_credit.owner)
        rows.append(dict(seed=seed,width=width,ticks=128,plastic_samples=len(mask),
                         eventless_plastic_samples=sa[-1],native_calls=b.native_calls,
                         trace_only_ticks=b.trace_only_ticks,factorized_calls=b.factorized_calls,accepted_l1=sb[-2],
                         endpoint_native_calls=endpoint_fast.native_calls,endpoint_factorized_calls=endpoint_fast.factorized_calls,
                         frame_tensor_bytes=payload(b.frames)[0],frame_tensors=payload(b.frames)[1],
                         timings_ns=samples,
                         capture_speedup_vs_always=statistics.median(v[0] for v in samples["always"])/
                                         statistics.median(v[0] for v in samples["factorized"]),
                         capture_settle_speedup_vs_always=statistics.median(v[1] for v in samples["always"])/
                                                statistics.median(v[1] for v in samples["factorized"]),
                         all_owner_decoder_frames_exact=True,
                         wrong_clock_and_repeat_rejected=True,no_capture_no_mesh_update=True))
    return dict(scope="isolated CPU native Mesh -> native SLL -> native Mesh.learn; synthetic held source",
                active_runtime_hooks=0,actual_physical_ticks_skipped=0,rows=rows)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))

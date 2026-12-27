"""Round06: actual 3×128 integrated native receipt and role admission."""
from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
from ziwago.organism.trainer_handoff import data_sha256


def _live(*, seed=19):
    core = fixture(seed, capacitance=2., ff_strength=.05, dwell=6)
    loop = core.spiking_language_loop
    first, second = controlled_inputs(2)
    out = core.life.present(core, first, plastic_override=False,
                            hippocampal_learning_override=False, route_lock_ids=[0,1])
    out.language_onset = True
    loop.predict(out, loop.token_ids)
    out = core.life.present(core, second, plastic_override=False,
                            hippocampal_learning_override=False, route_lock_ids=[0,1])
    out.language_onset = False
    assert any(bool((f.mesh_final_source >= 0).any()) for f in out.zone_event_frames)
    return core, out


def _changed(out, change):
    result=copy.copy(out)
    frames=list(out.zone_event_frames)
    i=next(i for i,f in enumerate(frames) if bool((f.mesh_final_source>=0).any()))
    f=frames[i]; win=f.mesh_final_source; z=int(win[win>=0][0]); cell=int((win[0]==z).nonzero()[0]);
    if change=="false_winner":
        activity=f.mesh_activity.clone(); activity[0,cell]=0.; frames[i]=replace(f,mesh_activity=activity)
    elif change=="false_silence":
        src=win.clone();src[0,cell]=-1;frames[i]=replace(f,mesh_final_source=src)
    elif change=="nan_raster":
        raster=f.spikes_by_zone.clone();raster[2,0,0]=float('nan');frames[i]=replace(f,spikes_by_zone=raster)
    elif change=="fractional_raster":
        raster=f.spikes_by_zone.clone();raster[z,0,0]=.5;frames[i]=replace(f,spikes_by_zone=raster)
    elif change=="inactive_winner":
        frames[i]=replace(f,active_zone_ids=tuple(cid for cid in f.active_zone_ids if cid!=z))
    elif change=="nan_route":
        route=f.zone_weights.clone();route[z]=float('nan');frames[i]=replace(f,zone_weights=route)
    elif change=="raw_source":
        proposal=f.mesh_winner_zones.clone();proposal[0,cell]=(z+1)%3
        frames[i]=replace(f,mesh_winner_zones=proposal)
    elif change=="inactive_afferent":
        ff=f.zone_afferents.clone();ff[2,0,0]=1.
        frames[i]=replace(f,zone_afferents=ff)
    elif change=="zero_route":
        route=f.zone_weights.clone();route[z]=0.
        frames[i]=replace(f,zone_weights=route)
    elif change=="negative_tick":
        frames=[replace(item,tick_id=item.tick_id-10000) for item in frames]
    elif change=="nan_afferent":
        ff=f.zone_afferents.clone();ff[z,0,0]=float('nan');frames[i]=replace(f,zone_afferents=ff)
    elif change=="ungrounded":
        raster=f.spikes_by_zone.clone();raster[z].zero_();frames[i]=replace(f,spikes_by_zone=raster)
    elif change=="overflow_pool":
        # Allowed max Mesh amplitude × finite max FF makes true pooling
        # overflow unavoidable, independent of the original small mass.
        ff=f.zone_afferents.clone();ff[z].fill_(torch.finfo(ff.dtype).max)
        activity=f.mesh_activity.clone();activity[0,cell]=2.
        frames[i]=replace(f,zone_afferents=ff,mesh_activity=activity)
    elif change=="missing_activity":
        frames[i]=replace(f,mesh_activity=None)
    else: raise AssertionError(change)
    result.zone_event_frames=tuple(frames)
    return result


@pytest.mark.parametrize('bad',["false_winner","false_silence","nan_raster","fractional_raster",
                                "inactive_winner","nan_route","raw_source","inactive_afferent","zero_route","negative_tick","nan_afferent",
                                "ungrounded","overflow_pool","missing_activity"])
def test_native_bad_physical_receipt_is_rejected_before_decoder_updates(bad):
    core,out=_live();loop=core.spiking_language_loop
    forged=_changed(out,bad)
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError):
        loop.predict(forged,loop.token_ids)
    assert data_sha256(core.export_runtime_state())==before
    # Recovery is a normal valid observation, not an accepted malformed score.
    score=loop.predict(out,loop.token_ids)
    assert torch.isfinite(score).all() and loop.last_spike_nonzero


@pytest.mark.parametrize('bad',["complex","negative","wrong_shape","overflow_cast"])
def test_native_role_trace_admission_before_parent_decoder_updates(bad):
    core,out=_live();loop=core.spiking_language_loop
    trace=torch.ones(8,256)
    if bad=="complex": trace=trace.to(torch.complex64)*(1+2j)
    elif bad=="negative":trace[0,0]=-1.
    elif bad=="wrong_shape":trace=trace[:,:255]
    elif bad=="overflow_cast":trace=trace.double().fill_(1e100)
    loop._active_role_aligned_trace=trace
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError):
        loop.predict(out,loop.token_ids)
    assert data_sha256(core.export_runtime_state())==before


def test_ordinary_native_receipt_retains_exact_feature_projection_and_real_role_binding():
    core,out=_live();loop=core.spiking_language_loop
    trace=torch.zeros(8,256)
    for i in range(8):trace[i,5*i:5*i+5]=1.
    loop._active_role_aligned_trace=trace
    score=loop.predict(out,loop.token_ids)
    assert loop.last_spike_nonzero and torch.isfinite(score).all()
    expected=trace.sum(0)*loop.last_mesh_vector_bins.abs().mean(0)
    expected=torch.nn.functional.normalize(expected,dim=0)
    torch.testing.assert_close(loop.last_features[128:384],expected,atol=0,rtol=0)
    assert torch.equal(loop.decoder_input(loop.last_features)@loop.w_projector,score)



def test_finite_large_role_amplitude_preserves_binding_direction_on_real_carrier():
    core,out=_live();loop=core.spiking_language_loop
    trace=torch.zeros(8,256)
    for i in range(8):trace[i,5*i:5*i+5]=1.
    loop._active_role_aligned_trace=trace
    normal=loop.cortical_features(out)[128:384].clone()
    loop._active_role_aligned_trace=trace*1e30
    huge=loop.cortical_features(out)[128:384].clone()
    assert float(normal.norm())>.99
    torch.testing.assert_close(huge,normal,rtol=2e-6,atol=2e-7)

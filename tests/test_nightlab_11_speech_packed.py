"""Packed native validation versus exact reference on actual owner receipts."""
from dataclasses import replace
from unittest.mock import patch
import random
import numpy as np
import pytest
import torch
from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
import ziwago.cognition.language.speech_trace as speech
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(autouse=True)
def isolate():
    saved=random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.get_num_threads()
    torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(saved[0]);np.random.set_state(saved[1]);torch.random.set_rng_state(saved[2]);torch.set_num_threads(saved[3])


def native(dwell=6):
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=dwell)
    out=c.life.present(c,controlled_inputs(1)[0],plastic_override=False,
                       hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
    frames=tuple(out.zone_event_frames)
    assert len(frames)==dwell
    return c,out,frames


def args(c):return dict(n_zones=c.moe_cortex.n_columns,width=64,bins=4,expected_population=c.moe_cortex.neurons_per_column)


@pytest.mark.parametrize('dwell',[3,6,17])
def test_actual_homogeneous_receipts_use_packed_path_and_exact_field(dwell):
    c,_,frames=native(dwell);kw=args(c);before=data_sha256(c.export_runtime_state())
    expected=speech._grounded_zone_trace_reference(frames,**kw)
    with patch.object(speech,'_grounded_zone_trace_reference',side_effect=AssertionError('unexpected fallback')):
        actual=speech.grounded_zone_trace(frames,**kw)
    assert torch.equal(actual,expected)
    assert data_sha256(c.export_runtime_state())==before


@pytest.mark.parametrize('kind',['source_range','clock','inactive_afferent','weights_nan','bad_proposal','negative_activity','fractional_raster','overflow_pool'])
def test_malformed_packed_receipts_raise_same_reference_error_before_owner_mutation(kind):
    c,_,frames=native(17);kw=args(c);before=data_sha256(c.export_runtime_state());f=frames[16]
    if kind=='source_range':
        t=f.mesh_final_source.clone();t[0,0]=99;bad=replace(f,mesh_final_source=t)
    elif kind=='clock':bad=replace(f,tick_id=frames[15].tick_id)
    elif kind=='inactive_afferent':
        t=f.zone_afferents.clone();t[2,0,0]=1;bad=replace(f,zone_afferents=t)
    elif kind=='weights_nan':
        t=f.zone_weights.clone();t[0]=float('nan');bad=replace(f,zone_weights=t)
    elif kind=='bad_proposal':
        t=f.mesh_winner_zones.clone();t[0,0]=99;bad=replace(f,mesh_winner_zones=t)
    elif kind=='negative_activity':
        t=f.mesh_activity.clone();t[0,0]=-1;bad=replace(f,mesh_activity=t)
    elif kind=='fractional_raster':
        t=f.spikes_by_zone.clone();t[0,0,0]=.5;bad=replace(f,spikes_by_zone=t)
    else:
        # Counterfactual legal finite drive, preserving source metadata;
        # force actual winning zone mass times FF out of FP32 range.
        choices=[j for j,v in enumerate(frames) if bool((v.mesh_final_source>=0).any())]
        k=choices[0];f=frames[k];t=f.zone_afferents.clone();idx=int(f.mesh_final_source[f.mesh_final_source>=0][0]);t[idx].fill_(torch.finfo(t.dtype).max)
        a=f.mesh_activity.clone();a[f.mesh_final_source==idx]=2.;bad=replace(f,zone_afferents=t,mesh_activity=a)
        frames=list(frames);frames[k]=bad
    if kind!='overflow_pool':frames=(*frames[:16],bad)
    with pytest.raises(ValueError) as ref:speech._grounded_zone_trace_reference(frames,**kw)
    with pytest.raises(ValueError) as got:speech.grounded_zone_trace(frames,**kw)
    assert str(ref.value)==str(got.value)
    assert data_sha256(c.export_runtime_state())==before


def test_heterogeneous_valid_native_receipts_fall_back_exactly():
    c,_,frames=native();kw=args(c)
    frames=(replace(frames[0],mesh_winner_zones=None),*frames[1:])
    expected=speech._grounded_zone_trace_reference(frames,**kw)
    with patch.object(speech,'_grounded_zone_trace_reference',wraps=speech._grounded_zone_trace_reference) as ref:
        actual=speech.grounded_zone_trace(frames,**kw)
    assert ref.call_count==1 and torch.equal(actual,expected)


def test_noncontiguous_native_receipts_preserve_exact_arithmetic():
    c,_,frames=native();kw=args(c)
    frames=tuple(replace(f,zone_afferents=f.zone_afferents.transpose(0,2).contiguous().transpose(0,2)) for f in frames)
    expected=speech._grounded_zone_trace_reference(frames,**kw)
    with patch.object(speech,'_grounded_zone_trace_reference',side_effect=AssertionError('unexpected fallback')):
        actual=speech.grounded_zone_trace(frames,**kw)
    assert torch.equal(actual,expected)

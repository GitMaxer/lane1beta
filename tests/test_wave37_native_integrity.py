"""Wave37 concrete CPU rollback and native physical capture boundary repairs."""
from unittest.mock import patch
import copy
import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_trace_first_trainer import tiny
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import _checkpoint_restore_transaction, _load_checkpoint_payload
from ziwago.evaluation.gates import copy_checkpoint_tensor
from ziwago.cortex.moe_cortex import load_runtime_tree
from ziwago.cognition.language.trace_capture import capture_native_observations


def sha(c):
    return data_sha256(c.export_runtime_state())


@pytest.mark.parametrize("kind", ["normal", "partial"])
def test_legitimate_numpy_checkpoint_write_is_versioned_rollback(kind):
    c=tiny_core()
    loop=c.spiking_language_loop
    loop.ensure_tokens(list(range(600)))
    bank=loop.w_projector  # actual SLL owner, >1 MiB
    assert bank.numel()*bank.element_size() >= 1<<20
    before=sha(c)
    version=bank._version
    with pytest.raises(RuntimeError,match="late checkpoint failure|partial copy failure"):
        with _checkpoint_restore_transaction(c):
            if kind=="partial":
                def fail(dst,src,**kw):
                    dst.flat[0]=src.flat[0]
                    raise RuntimeError("partial copy failure")
                with patch.object(np,"copyto",side_effect=fail):
                    copy_checkpoint_tensor(torch.full_like(bank,.125),out=bank)
            else:
                copy_checkpoint_tensor(torch.full_like(bank,.125),out=bank)
                assert bank._version==version+1
                raise RuntimeError("late checkpoint failure")
    assert loop.w_projector is bank
    assert sha(c)==before


def test_public_mmap_runtime_restore_late_failure_preserves_full_owner(tmp_path):
    c=tiny_core()
    c.spiking_language_loop.ensure_tokens(list(range(600)))
    bank=c.spiking_language_loop.w_projector
    source=c.export_runtime_state()
    source["spiking_language_loop"]["w_projector"].mul_(-1.)
    path=tmp_path/"runtime.pt";torch.save(source,path)
    mapped,used=_load_checkpoint_payload(path,mmap=True)
    assert used is True
    before=sha(c)
    original=c._apply_runtime_state_snapshot
    changed=[]
    def after(*a,**kw):
        result=original(*a,**kw)
        if not changed:
            changed.append(True)
            assert not torch.equal(bank,source["spiking_language_loop"]["w_projector"]*-1.)
            raise RuntimeError("late native runtime mmap failure")
        return result
    with patch.object(c,"_apply_runtime_state_snapshot",side_effect=after):
        with pytest.raises(RuntimeError,match="late native runtime mmap failure"):
            c.load_runtime_state(mapped,checkpoint_mmap=True)
    assert changed
    assert c.spiking_language_loop.w_projector is bank
    assert sha(c)==before


@pytest.mark.parametrize("src_dtype,out_dtype",[(torch.float32,torch.float32),
                                                (torch.bfloat16,torch.bfloat16),
                                                (torch.float32,torch.bfloat16)])
def test_mmap_copy_owns_destination_bytes_and_bumps_shared_version(tmp_path,src_dtype,out_dtype):
    values=torch.linspace(-1,1,77,dtype=src_dtype).reshape(7,11)
    path=tmp_path/"mmap.pt";torch.save({"v":values},path)
    mapped,used=_load_checkpoint_payload(path,mmap=True)
    assert used is True
    parent=torch.zeros((7,13),dtype=out_dtype)
    out=parent[:,:11]  # actual noncontiguous readout bank view
    expected=values.to(out_dtype);version=parent._version
    ret=copy_checkpoint_tensor(mapped["v"],out=out)
    assert ret is out
    assert torch.equal(out,expected)
    assert parent._version==version+1
    assert out.data_ptr()!=mapped["v"].data_ptr()
    assert not parent[:,11:].any()
    unchanged=out._version
    assert copy_checkpoint_tensor(out,out=out) is out
    assert out._version==unchanged


def test_bfloat16_mmap_runtime_tree_reuses_actual_destination(tmp_path):
    values=torch.linspace(-1.,1.,16,dtype=torch.bfloat16).reshape(4,4).t()
    path=tmp_path/"bf16.pt";torch.save({"v":values},path)
    mapped,used=_load_checkpoint_payload(path,mmap=True)
    assert used is True
    out=torch.zeros_like(values)
    version=out._version
    ret=load_runtime_tree(out,mapped["v"],_reuse_current_tensors=True,_copy_checkpoint_tensors=True)
    assert ret is out and torch.equal(out,values)
    assert out._version==version+1


@pytest.mark.parametrize("existing", [False, True])
def test_native_generation_failure_telemetry_disabled_full_sha(existing):
    c=tiny_core()
    c._neuromod_reference=dict(c._raw_neuromod_gains())
    for i in range(1,17):c.dendritic_plateau_readout._ensure_token_col(i)
    loop=c.spiking_language_loop
    loop.ensure_tokens(c.dendritic_plateau_readout.col_to_tok)
    c.set_collect_telemetry(False)
    if existing:
        for i,col in enumerate(c.moe_cortex.columns):
            for syn in (col.w_ff,col.w_fb,col.w_rec):
                syn._pdsr_open_rows_deferred=torch.tensor(12345+i)
    original=c._language_token_distribution
    prompt="neurons integrate sensory signals"
    for _ in range(2):
        before=sha(c);observed=[]
        def fail(*a,**kw):
            original(*a,**kw)
            observed.append(True)
            assert all(hasattr(s,"_pdsr_open_rows_deferred")
                       for col in c.moe_cortex.columns for s in (col.w_ff,col.w_fb,col.w_rec))
            raise RuntimeError("native late rollback failure")
        with patch.object(c,"_language_token_distribution",side_effect=fail):
            with pytest.raises(RuntimeError,match="native late rollback failure"):
                c.pure_neural_generate_response(prompt,max_tokens=4)
        assert observed==[True]
        assert sha(c)==before


@pytest.mark.parametrize("packed",[False,True])
@pytest.mark.parametrize("defect",["source_activity","nonbinary_spike"])
def test_capture_rejects_tampered_real_native_frame(tiny,packed,defect):
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.ticks_per_token=2;cfg.language_full_window=True
    tiny.enable_integrated_organism(cfg)
    m=tiny.moe_cortex;m.capture_zone_afferents=True
    for col in m.columns:
        col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.fill_(2.);col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
    loop=tiny.spiking_language_loop
    loop.learning_enabled=False
    out=tiny.life.tick(tiny,torch.ones(64)*3.)
    frame=out.zone_event_frames[0]
    assert int((frame.mesh_final_source>=0).sum())>1
    out.language_onset=True
    # Positive control: same real physical observation accepted first.
    with capture_native_observations(loop,packed_frame_evidence=packed) as cap:
        loop.cortical_features(out)
    assert cap.observations[0].eventful
    if defect=="source_activity":
        ix=torch.nonzero(frame.mesh_final_source>=0)[0].tolist()
        frame.mesh_final_source[tuple(ix)]=-1
    else:
        ix=torch.nonzero(frame.spikes_by_zone>0)[0].tolist()
        frame.spikes_by_zone[tuple(ix)]=.5
    with pytest.raises(ValueError,match="final Mesh source/raster/activity"):
        with capture_native_observations(loop,packed_frame_evidence=packed) as cap:
            loop.cortical_features(out)
    assert "_event_code" not in vars(loop) and "cortical_features" not in vars(loop)

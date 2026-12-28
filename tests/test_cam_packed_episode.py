"""Lossless native episode codec and actual resident read path."""
import torch
import pytest
from tools.probes.cam_native_phase29 import run
from ziwago.research.cam_packed_episode import PackedTensor


@pytest.mark.parametrize("tensor",[torch.tensor([0.,-0.,1.]),torch.zeros(64),
    torch.ones(32,dtype=torch.int64),torch.empty(0),torch.tensor([True,False])])
def test_exact_packed_bits_dtype_shape(tensor):
    plan=PackedTensor.seal(tensor);decoded=plan.tensor()
    assert decoded.dtype==tensor.dtype and decoded.shape==tensor.shape
    assert torch.equal(decoded.reshape(-1).view(torch.uint8),tensor.reshape(-1).view(torch.uint8))


def test_actual_packed_native_owner_releases_dense_and_matches_reads():
    r=run(17)
    assert r["storage"]["dense_tensor_objects_still_live"]==0
    assert r["storage"]["packed_tensor_payload_bytes"]<r["storage"]["dense_tensor_storage_bytes"]
    assert r["exact_match"] and r["native_dense"]==r["native_packed"]
    assert len(r["native_packed"]["physical"])==48

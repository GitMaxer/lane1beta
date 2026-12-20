from __future__ import annotations

import pytest
import torch

from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.column_accelerator import host_projection, resident_synapses
from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.cortex.ordered_projection import ordered_cuda, ordered_reference


def _column(seed: int) -> CorticalColumn:
    col = CorticalColumn(ZoneCfg(name="SENS", g=0.5, n_neurons=8,
                                 n_pv=2, n_sst=2, n_vip=2), 4, 8,
                         USNeuronCfg(stochastic=False),
                         USSynapseCfg(density=1.0), seed=seed)
    col.reset_state(1, device="cpu")
    return col


def test_partial_host_paths_scope_and_accounting_are_isolated():
    first, second, outside = _column(29), _column(31), _column(32)
    first.w_rec.enable_block_sparse = True
    first.w_fb.enable_block_sparse = True
    second.w_rec.enable_block_sparse = True
    x = torch.ones(1, 8)
    w = torch.ones(3, 8)
    assert host_projection(first.w_rec) is None

    with resident_synapses([first, second], "cpu", paths=("w_rec", "w_fb"),
                           host_paths=("w_rec",)) as stats:
        callbacks = [host_projection(s) for s in
                     (first.w_rec, first.w_fb, second.w_rec)]
        assert callbacks[0] is not None
        assert callbacks[1] is None and callbacks[2] is not None
        assert host_projection(outside.w_rec) is None
        result = callbacks[0](x, w)
        torch.testing.assert_close(result, x @ w.t(), rtol=0, atol=0)
        assert stats["host_matvecs"] == 1
        assert stats["host_block_bytes"] == x.nbytes + w.nbytes

    assert host_projection(first.w_rec) is None
    assert host_projection(second.w_rec) is None


def test_partial_host_path_remains_scoped_and_storage_restores_after_exception():
    col = _column(37)
    col.w_fb.enable_block_sparse = True
    original = col.w_fb.w_fast
    before = original.clone()
    with pytest.raises(RuntimeError, match="sentinel"):
        with resident_synapses([col], "cpu", paths=("w_fb",),
                               host_paths=("w_fb",)) as stats:
            assert host_projection(col.w_fb) is not None
            assert host_projection(col.w_rec) is None
            col.w_fb.w_fast.add_(1)
            raise RuntimeError("sentinel")
    assert col.w_fb.w_fast is original
    torch.testing.assert_close(original, before + 1, rtol=0, atol=0)
    assert host_projection(col.w_fb) is None
    assert stats["host_matvecs"] == 0
    assert stats["host_block_bytes"] == 0


@pytest.mark.parametrize("kwargs", [
    {"host_matvec": True, "host_paths": ("w_rec",)},
    {"host_paths": ()},
    {"host_paths": ("w_rec", "w_rec")},
    {"paths": ("w_rec",), "host_paths": ("w_fb",)},
    {"paths": ("w_rec",), "host_paths": ("w_rec", "w_fb")},
])
def test_invalid_partial_host_path_selection_is_rejected(kwargs):
    col = _column(41)
    options = {"paths": ("w_rec", "w_fb"), **kwargs}
    with pytest.raises(ValueError):
        with resident_synapses([col], "cpu", **options):
            pytest.fail("invalid host path selection was accepted")


def _direct_ordered_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Explicit four-line reduction with separate pair and tail operations."""
    rows, width = w.shape
    result = torch.empty((1, rows), dtype=torch.float32)
    for row in range(rows):
        lanes = [torch.tensor(0.0, dtype=torch.float32) for _ in range(4)]
        end = width - width % 4
        for j in range(0, end, 4):
            for lane in range(4):
                product = torch.mul(w[row, j + lane], x[0, j + lane])
                lanes[lane] = torch.add(lanes[lane], product)
        left = torch.add(lanes[0], lanes[2])
        right = torch.add(lanes[1], lanes[3])
        if width & 2:
            left = torch.add(left, torch.mul(w[row, end], x[0, end]))
            right = torch.add(right, torch.mul(w[row, end + 1], x[0, end + 1]))
        total = torch.add(left, right)
        if width & 1:
            total = torch.add(total, torch.mul(w[row, width - 1], x[0, width - 1]))
        result[0, row] = total
    return result


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
def test_ordered_reference_matches_explicit_four_line_fp32_reduction(width):
    x = torch.tensor([[(-1.0 if j % 2 else 1.0) * (j + 0.375)
                       for j in range(width)]], dtype=torch.float32)
    w = torch.tensor([[(-1.0 if (i + j) % 2 else 1.0) * (i + 1.25) / (j + 1)
                       for j in range(width)] for i in range(5)], dtype=torch.float32)
    torch.testing.assert_close(ordered_reference(x, w),
                               _direct_ordered_fp32(x, w), rtol=0, atol=0)


@pytest.mark.parametrize("x,w", [
    (torch.empty((1, 0), dtype=torch.float32), torch.empty((2, 0), dtype=torch.float32)),
    (torch.ones((2, 4), dtype=torch.float32), torch.ones((3, 4), dtype=torch.float32)),
    (torch.ones((1, 4), dtype=torch.float32), torch.ones((3, 5), dtype=torch.float32)),
    (torch.ones((1, 8), dtype=torch.float32)[:, ::2], torch.ones((3, 4), dtype=torch.float32)),
    (torch.ones((1, 4), dtype=torch.float64), torch.ones((3, 4), dtype=torch.float64)),
])
def test_ordered_reference_rejects_invalid_shapes_layout_or_dtype(x, w):
    with pytest.raises(ValueError):
        ordered_reference(x, w)


def test_ordered_cuda_rejects_cpu_inputs_without_using_gpu():
    with pytest.raises(ValueError, match="requires CUDA"):
        ordered_cuda(torch.ones((1, 4), dtype=torch.float32),
                     torch.ones((3, 4), dtype=torch.float32))


def test_qualify_uses_rectangular_shapes_and_preserves_global_rng(monkeypatch):
    from ziwago.cortex import ordered_projection

    seen = []

    def reference_cuda(x, w):
        seen.append((tuple(x.shape), tuple(w.shape), x.device.type, w.device.type))
        return ordered_projection.ordered_reference(x, w)

    monkeypatch.setattr(ordered_projection, "ordered_cuda", reference_cuda)
    state = torch.random.get_rng_state().clone()
    sizes = [1,2,3,4,6,7,8,9]
    try:
        ordered_projection.qualify("cpu", rows=5, width=9)
    except RuntimeError as exc:
        # A CPU whose matmul uses another reduction order must reject the
        # qualification before attempting the mocked device comparison.
        assert "CPU dot order differs" in str(exc)
        assert len(seen) < len(sizes)
        assert [shape[1] for _,shape,_,_ in seen] == sizes[:len(seen)]
        assert f"5x{sizes[len(seen)]}," in str(exc)
    else:
        assert seen
        assert all(wshape[0] == 5 and xshape[0] == 1 and
                   xshape[1] == wshape[1] and devx == devw == "cpu"
                   for xshape, wshape, devx, devw in seen)
        assert [shape[1] for _,shape,_,_ in seen] == sizes
    assert torch.equal(torch.random.get_rng_state(), state)

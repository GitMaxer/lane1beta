"""Standalone P3 source feature row; no native owner or decoder."""
from dataclasses import FrozenInstanceError, replace
from itertools import product
import math
import struct
import pytest
import torch

from tools.probes.deep_research.native_count_latency_archive import (
    CountLatencySource,
    NativeCountLatencyRow,
    MAX_TICKS,
    MAX_COORDINATES,
    MAX_RASTER_CELLS,
)

SOURCE_HASH = "a" * 64

def source(n, d, *, tau=20.0, coordinates=None, start=41, identity=SOURCE_HASH):
    return CountLatencySource(identity, tuple(range(d)) if coordinates is None else coordinates, start, n, tau)

def ticks(s):
    return dict(observed_tick_ids=tuple(range(s.tick_start, s.tick_start + s.tick_count)), valid_ticks=(True,) * s.tick_count)

def from_spikes(x, s):
    return NativeCountLatencyRow.from_spikes(x, source=s, **ticks(s))

def from_rates(c, l, s):
    return NativeCountLatencyRow.from_native_rates(c, l, source=s, **ticks(s))

def restored(row):
    return row.restore_native_rates(expected_source=row.source, expected_sha256=row.sha256)

def features(row):
    return row.restore_features(expected_source=row.source, expected_sha256=row.sha256)

def bits_equal(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))

@pytest.mark.parametrize("n", range(1, 9))
def test_exhaustive_attainable_binary_raster_patterns(n):
    # Independent Python enumeration of every column's binary time pattern,
    # including no events, first-at-last and all ticks occupied.
    patterns = list(product((False, True), repeat=n))
    s = source(n, len(patterns), coordinates=tuple(reversed(range(len(patterns)))))
    x = torch.tensor(patterns, dtype=torch.bool).T  # noncontiguous source view
    row = from_spikes(x, s)
    observed_counts = [sum(p) for p in patterns]
    observed_codes = [n - p.index(True) if any(p) else 0 for p in patterns]
    c, l = restored(row)
    cc, ff = features(row)
    want_c = torch.tensor(observed_counts, dtype=torch.float32) / n
    want_l = torch.tensor(observed_codes, dtype=torch.float32) / n
    raw_first = torch.tensor([p.index(True) if any(p) else 0 for p in patterns], dtype=torch.float32)
    want_f = torch.where(torch.tensor([any(p) for p in patterns]), torch.exp(-raw_first / s.tau_ticks), torch.zeros(len(patterns)))
    assert bits_equal(c, want_c) and bits_equal(l, want_l)
    assert bits_equal(cc, want_c) and bits_equal(ff, want_f)
    assert row == from_rates(c, l, s)
    attainable = {(0, 0)} | {(count, code) for code in range(1, n+1) for count in range(1, code+1)}
    assert set(zip(observed_counts, observed_codes)) == attainable

@pytest.mark.parametrize("tau", [0.125, 1.0, 20.0, 20.25, 1e-38 * 2, 1e38])
def test_upstream_exact_fp32_count_code_and_decay(tau):
    n, d = 36, 32
    s = source(n, d, tau=tau)
    x = torch.rand(n, d, generator=torch.Generator().manual_seed(7)) < .05
    x[:, 0] = False
    x[0, 1] = True
    x[:, 2] = True
    x[-1, 3] = True
    x = x.float()
    row = from_spikes(x, s)
    # This is the original pinned Deep branch arithmetic for valid rows.
    b = x.bool()
    c0 = b.sum(0).float() / n
    first = b.to(torch.int64).argmax(0)
    l0 = torch.where(b.any(0), n - first, torch.zeros_like(first)).float() / n
    q = (l0.double() * n).round()
    f0 = torch.where(q > 0, torch.exp(-(n - q.float()) / tau), torch.zeros_like(l0))
    c, l = restored(row)
    cc, ff = features(row)
    assert bits_equal(c, c0) and bits_equal(l, l0)
    assert bits_equal(cc, c0) and bits_equal(ff, f0)
    assert bool(torch.isfinite(ff).all())
    assert ff[0] == 0 and ff[1] == 1

@pytest.mark.parametrize("counts,codes", [
    ([4], [1]),  # Both finite and on exact grid, but no such binary raster exists.
    ([2], [1]),
    ([0], [1]),  # Presence mismatch.
    ([1], [0]),
    ([5], [4]),
    ([1], [5]),
    ([-1], [1]),
])
def test_unattainable_pair_rejects_before_restore(counts, codes):
    s = source(4, 1)
    c = torch.tensor(counts, dtype=torch.float32) / 4
    l = torch.tensor(codes, dtype=torch.float32) / 4
    with pytest.raises(ValueError):
        from_rates(c, l, s)

@pytest.mark.parametrize("bad", [0.1, float("nan"), float("inf"), -0.0, -0.25, 1.25])
def test_exact_fp32_integer_grid_and_finite_rates(bad):
    s = source(4, 1)
    a = torch.tensor([bad], dtype=torch.float32)
    with pytest.raises(ValueError):
        from_rates(a, a, s)

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.0, -1.0, 0.5, 2.0])
def test_invalid_binary_raster_refusal(bad):
    s = source(3, 1)
    with pytest.raises(ValueError):
        from_spikes(torch.tensor([[0.0], [bad], [1.0]], dtype=torch.float32), s)

@pytest.mark.parametrize("tau", [True, 0, -1.0, float("nan"), float("inf"), 1e-100, 1e-40, 1e100, "20"])
def test_invalid_or_unrepresentable_tau_rejected_at_source(tau):
    with pytest.raises(ValueError):
        source(4, 1, tau=tau)

@pytest.mark.parametrize("coord", [(), (2, 2), (-1,), (True,), (1 << 64,), [1, 2]])
def test_source_coordinate_exact_domain(coord):
    with pytest.raises(ValueError):
        source(4, len(coord), coordinates=coord)

@pytest.mark.parametrize("n,d,start", [
    (0, 1, 0), (MAX_TICKS+1, 1, 0), (1, 0, 0),
    (1, MAX_COORDINATES+1, 0), (257, MAX_COORDINATES, 0),
    (4, 1, -1), (4, 1, (1 << 63)-2), (True, 1, 0),
])
def test_source_geometry_bounds_before_any_raster(n, d, start):
    with pytest.raises(ValueError):
        source(n, d, start=start)

@pytest.mark.parametrize("tick_ids,valid", [
    ((41, 42, 44), (True, True, True)),
    ((41, 41, 42), (True, True, True)),
    ((41, 42, 43), (True, False, True)),
    ((41, 42, 43), (True, 1, True)),
    ((41, 42), (True, True)),
    ((41, 42, 43), (True, True)),
    ([41, 42, 43], (True, True, True)),
    ((41, 42, 43), [True, True, True]),
])
def test_no_missing_invalid_or_inferred_tick_admission(tick_ids, valid):
    s = source(3, 1)
    x = torch.zeros(3, 1)
    with pytest.raises(ValueError):
        NativeCountLatencyRow.from_spikes(x, source=s, observed_tick_ids=tick_ids, valid_ticks=valid)

def test_shape_device_dtype_layout_are_explicit():
    s = source(4, 2)
    for x in (
        torch.zeros(5, 2), torch.zeros(4, 3), torch.zeros(2),
        torch.zeros(4, 2, dtype=torch.float64), torch.zeros(4, 2, dtype=torch.int64),
        torch.zeros(4, 2, device="meta"), torch.zeros(4, 2).to_sparse(),
        torch.nn.Parameter(torch.zeros(4, 2)),
    ):
        with pytest.raises(ValueError):
            from_spikes(x, s)
    for x in (torch.zeros(2, dtype=torch.float64), torch.zeros(1, 2), torch.zeros(3)):
        with pytest.raises(ValueError):
            from_rates(x, x, s)

def test_source_receipt_order_coordinate_time_and_tau_bind_row():
    s = source(4, 2, coordinates=(21, 7))
    x = torch.tensor([[False, True], [True, False], [False, True], [False, False]])
    a = from_spikes(x, s)
    other_sources = [
        replace(s, source_receipt_sha256="b" * 64),
        replace(s, coordinate_ids=(7, 21)),
        replace(s, tick_start=42),
        replace(s, tau_ticks=21.0),
    ]
    for other in other_sources:
        b = from_spikes(x, other)
        assert a.sha256 != b.sha256
        with pytest.raises(ValueError):
            a.restore_features(expected_source=other, expected_sha256=a.sha256)
        with pytest.raises(ValueError):
            a.restore_native_rates(expected_source=s, expected_sha256=b.sha256)
    with pytest.raises(ValueError):
        a.restore_native_rates(expected_source=s, expected_sha256="f" * 64)

def test_immutable_owned_payload_and_independent_readbacks():
    s = source(4, 2)
    x = torch.tensor([[0., 1.], [1., 0.], [0., 1.], [0., 0.]])
    row = from_spikes(x, s)
    c, l = restored(row)
    original_c, original_l = c.clone(), l.clone()
    x.fill_(1)
    c.zero_(); l.zero_()
    cc, ll = restored(row)
    assert bits_equal(cc, original_c) and bits_equal(ll, original_l)
    with pytest.raises(FrozenInstanceError):
        row.count_payload = bytes(4)
    with pytest.raises(FrozenInstanceError):
        s.tick_start = 100
    with pytest.raises(ValueError):
        NativeCountLatencyRow(s, bytearray(4), bytes(4))
    with pytest.raises(ValueError):
        NativeCountLatencyRow(s, bytes(2), bytes(4))
    with pytest.raises(ValueError):
        NativeCountLatencyRow(s, struct.pack("<HH", 4, 0), struct.pack("<HH", 1, 0))
    report = row.report()
    assert report["integer_payload_bytes"] == 8
    assert report["logical_original_fp32_count_code_bytes"] == 16
    assert report["logical_provenance_binding_bytes"] > 0
    assert not report["reconstructs_full_raster"]

def test_feature_row_not_invertible_raster():
    s = source(5, 1)
    a = torch.tensor([[1], [1], [0], [0], [0]], dtype=torch.bool)
    b = torch.tensor([[1], [0], [0], [0], [1]], dtype=torch.bool)
    assert not torch.equal(a, b)
    # Both have the same count and first tick. This is intentionally a feature
    # representation, never claimed to recover the original temporal raster.
    assert from_spikes(a, s) == from_spikes(b, s)

def test_max_denominator_uint16_edge_without_large_width():
    s = source(MAX_TICKS, 1)
    row = from_rates(torch.ones(1), torch.ones(1), s)
    assert row.count_payload == b"\xff\xff" and row.code_payload == b"\xff\xff"
    c, l = features(row)
    assert c.item() == l.item() == 1

def test_readback_is_cpu_even_under_unrelated_default_device():
    s = source(4, 2)
    x = torch.tensor([[False, True], [True, False], [False, True], [False, False]], device="cpu")
    row = from_spikes(x, s)
    with torch.device("meta"):
        c, l = restored(row)
        cc, ff = features(row)
        rr = from_spikes(x, s)
    assert c.device.type == l.device.type == cc.device.type == ff.device.type == "cpu"
    assert row == rr
    assert bits_equal(c, cc)

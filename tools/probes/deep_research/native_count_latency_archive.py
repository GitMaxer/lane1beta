"""Opt-in exact CPU count/first-latency *feature row*, not a spike archive.

Adapted from Deep research P3's count/latency representation. Source identity,
ordered coordinates, valid consecutive tick geometry and the latency decay
constant are explicit. Integer count and reverse first-tick code are sufficient
for the recorded FP32 features, not for reconstructing the original raster.
No native owner, decoder, default runtime policy or checkpoint integration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import struct
import torch


# Bound input work before allocating full-raster temporaries. No claim about
# total process RSS, GPU behavior or a universally beneficial packed archive.
MAX_TICKS = 65_535
MAX_COORDINATES = 8_192
MAX_RASTER_CELLS = 2_097_152
_MAX_ID = (1 << 63) - 1
_FP32 = torch.float32


def _digest_text(v: str) -> bool:
    return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _exact_id(v: int) -> bool:
    return type(v) is int and 0 <= v <= _MAX_ID


@dataclass(frozen=True, slots=True)
class CountLatencySource:
    """Caller-supplied observed source receipt and exact ordered row geometry.

    The caller must bind the supplied source receipt to its actual observation.
    This standalone representation cannot authenticate native event provenance.
    Tau is in physical tick units; nonconsecutive or invalid observations are
    refused, not interpolated, compressed into valid time, or silently omitted.
    """

    source_receipt_sha256: str
    coordinate_ids: tuple[int, ...]
    tick_start: int
    tick_count: int
    tau_ticks: float = 20.0

    def __post_init__(self):
        if not _digest_text(self.source_receipt_sha256):
            raise ValueError("invalid source receipt identity")
        if (
            type(self.coordinate_ids) is not tuple
            or not 1 <= len(self.coordinate_ids) <= MAX_COORDINATES
            or any(not _exact_id(i) for i in self.coordinate_ids)
            or len(set(self.coordinate_ids)) != len(self.coordinate_ids)
        ):
            raise ValueError("invalid or duplicate ordered source coordinates")
        if (
            not _exact_id(self.tick_start)
            or type(self.tick_count) is not int
            or not 1 <= self.tick_count <= MAX_TICKS
            or self.tick_start > _MAX_ID - (self.tick_count - 1)
            or self.tick_count * len(self.coordinate_ids) > MAX_RASTER_CELLS
        ):
            raise ValueError("invalid or unsupported source tick geometry")
        if type(self.tau_ticks) not in (int, float):
            raise ValueError("invalid latency decay constant")
        try:
            tau = float(self.tau_ticks)
            tau32 = struct.unpack("<f", struct.pack("<f", tau))[0]
        except (OverflowError, struct.error):
            raise ValueError("invalid latency decay constant") from None
        if not math.isfinite(tau) or not math.isfinite(tau32) or tau <= 0 or tau32 < torch.finfo(_FP32).tiny:
            raise ValueError("invalid latency decay constant")
        object.__setattr__(self, "tau_ticks", tau)

    @property
    def width(self) -> int:
        return len(self.coordinate_ids)

    def verify_ticks(self, observed_tick_ids: tuple[int, ...], valid_ticks: tuple[bool, ...]) -> None:
        """Require one actual valid observation for every consecutive tick."""
        n = self.tick_count
        if (
            type(observed_tick_ids) is not tuple
            or len(observed_tick_ids) != n
            or type(valid_ticks) is not tuple
            or len(valid_ticks) != n
        ):
            raise ValueError("missing or unsupported source tick receipts")
        for j, (tick, valid) in enumerate(zip(observed_tick_ids, valid_ticks)):
            if not _exact_id(tick) or tick != self.tick_start + j or valid is not True:
                raise ValueError("invalid or nonconsecutive source tick receipt")

    def _binding(self) -> bytes:
        return (
            bytes.fromhex(self.source_receipt_sha256)
            + struct.pack("<QIId", self.tick_start, self.tick_count, self.width, self.tau_ticks)
            + struct.pack("<" + "Q" * self.width, *self.coordinate_ids)
        )


def _cpu_strided(x, shape, dtypes) -> bool:
    return (
        type(x) is torch.Tensor
        and x.layout == torch.strided
        and x.device.type == "cpu"
        and x.dtype in dtypes
        and tuple(x.shape) == shape
    )


def _validate_pair(counts: tuple[int, ...], codes: tuple[int, ...], n: int) -> None:
    for count, code in zip(counts, codes):
        # If first spike is at index n-code, there are exactly code positions
        # left including the first; no count>code row can ever occur.
        if not 0 <= count <= code <= n or (count == 0) != (code == 0):
            raise ValueError("unattainable count/first-latency row")


def _exact_rate_codes(rate: torch.Tensor, n: int) -> tuple[int, ...]:
    if not bool(torch.isfinite(rate).all()):
        raise ValueError("nonfinite native rate")
    integer = (rate.detach().double() * n).round()
    if bool(((integer < 0) | (integer > n)).any()):
        raise ValueError("native rate outside count domain")
    # torch.equal alone treats +0 and -0 as equal. Native integer-derived
    # FP32 rates have positive zero; require the true same FP32 bit pattern.
    integer = integer.to(torch.int64)
    restored = integer.float() / n
    if not torch.equal(restored.contiguous().view(torch.int32), rate.detach().contiguous().view(torch.int32)):
        raise ValueError("native rate is not the exact FP32 integer-count grid")
    return tuple(int(i) for i in integer.tolist())


@dataclass(frozen=True, slots=True)
class NativeCountLatencyRow:
    """Immutable integer-backed row with caller-checked exact source binding.

    Count payload and reverse first-tick code payload are each uint16 little
    endian in the exact ordered source-coordinate sequence. The row digest
    binds their bytes and metadata; it is not proof of actual native identity.
    Public constructors validate semantic attainability. No file reader,
    arbitrary checkpoint loader or default archive path is provided.
    """

    source: CountLatencySource
    count_payload: bytes
    code_payload: bytes
    sha256: str = field(init=False)

    def __post_init__(self):
        if type(self.source) is not CountLatencySource:
            raise ValueError("invalid count/latency source geometry")
        width = self.source.width
        if (
            type(self.count_payload) is not bytes
            or type(self.code_payload) is not bytes
            or len(self.count_payload) != 2 * width
            or len(self.code_payload) != 2 * width
        ):
            raise ValueError("invalid count/latency payload geometry")
        counts, codes = self._integer_pair()
        _validate_pair(counts, codes, self.source.tick_count)
        object.__setattr__(self, "sha256", self._digest())

    @classmethod
    def _from_integers(cls, source, counts, codes):
        _validate_pair(counts, codes, source.tick_count)
        fmt = "<" + "H" * source.width
        return cls(source, struct.pack(fmt, *counts), struct.pack(fmt, *codes))

    @classmethod
    @torch.no_grad()
    def from_spikes(
        cls,
        spikes: torch.Tensor,
        *,
        source: CountLatencySource,
        observed_tick_ids: tuple[int, ...],
        valid_ticks: tuple[bool, ...],
    ) -> NativeCountLatencyRow:
        """Derive exact native feature statistics from caller-observed binary raster."""
        if type(source) is not CountLatencySource:
            raise ValueError("invalid count/latency source geometry")
        source.verify_ticks(observed_tick_ids, valid_ticks)
        if not _cpu_strided(spikes, (source.tick_count, source.width), (torch.bool, _FP32)):
            raise ValueError("expected bounded CPU bool or binary FP32 raster")
        # Own one bounded snapshot before all value-dependent extraction.
        # Caller must present a stable observation during the snapshot copy.
        observation = spikes.detach().clone()
        if observation.dtype == _FP32:
            if (
                not bool(torch.isfinite(observation).all())
                or not bool(((observation == 0) | (observation == 1)).all())
                or bool(torch.signbit(observation).any())
            ):
                raise ValueError("invalid binary native spike observation")
        s = observation.bool()
        counts = s.sum(0, dtype=torch.int64)
        first = s.to(torch.int64).argmax(0)
        code = torch.where(counts > 0, source.tick_count - first, torch.zeros_like(first))
        return cls._from_integers(source, tuple(counts.tolist()), tuple(code.tolist()))

    @classmethod
    @torch.no_grad()
    def from_native_rates(
        cls,
        counts: torch.Tensor,
        first_codes: torch.Tensor,
        *,
        source: CountLatencySource,
        observed_tick_ids: tuple[int, ...],
        valid_ticks: tuple[bool, ...],
    ) -> NativeCountLatencyRow:
        """Admit an already observed exact count/code row, not arbitrary latencies.

        Inputs are original FP32 values c/n and (n-first)/n, with code 0 for
        absent spikes. Decayed floating latency values are not reversible here.
        """
        if type(source) is not CountLatencySource:
            raise ValueError("invalid count/latency source geometry")
        source.verify_ticks(observed_tick_ids, valid_ticks)
        if not (
            _cpu_strided(counts, (source.width,), (_FP32,))
            and _cpu_strided(first_codes, (source.width,), (_FP32,))
        ):
            raise ValueError("expected bounded CPU FP32 count and reverse-code row")
        n = source.tick_count
        return cls._from_integers(source, _exact_rate_codes(counts.detach().clone(), n), _exact_rate_codes(first_codes.detach().clone(), n))

    def _integer_pair(self):
        fmt = "<" + "H" * self.source.width
        return struct.unpack(fmt, self.count_payload), struct.unpack(fmt, self.code_payload)

    def _digest(self) -> str:
        h = hashlib.sha256(b"ziwago.research.native-count-latency-row.v1\0")
        h.update(self.source._binding())
        h.update(self.count_payload)
        h.update(self.code_payload)
        return h.hexdigest()

    def _verify_expected(self, expected_source: CountLatencySource, expected_sha256: str):
        if (
            type(expected_source) is not CountLatencySource
            or expected_source != self.source
            or not _digest_text(expected_sha256)
            or expected_sha256 != self.sha256
            or expected_sha256 != self._digest()
        ):
            raise ValueError("count/latency row source binding mismatch")

    @torch.no_grad()
    def restore_native_rates(self, *, expected_source: CountLatencySource, expected_sha256: str):
        """Return independent exact FP32 count and reverse-code source rows."""
        self._verify_expected(expected_source, expected_sha256)
        c, l = self._integer_pair()
        n = self.source.tick_count
        return torch.tensor(c, dtype=_FP32, device="cpu") / n, torch.tensor(l, dtype=_FP32, device="cpu") / n

    @torch.no_grad()
    def restore_features(self, *, expected_source: CountLatencySource, expected_sha256: str):
        """Return independent native FP32 count and exp(-first/tau) features."""
        self._verify_expected(expected_source, expected_sha256)
        c, l = self._integer_pair()
        n = self.source.tick_count
        counts = torch.tensor(c, dtype=_FP32, device="cpu") / n
        q = torch.tensor(l, dtype=_FP32, device="cpu")
        latency = torch.where(q > 0, torch.exp(-(n - q) / self.source.tau_ticks), torch.zeros_like(q))
        if not bool(torch.isfinite(latency).all()):
            raise ValueError("nonfinite materialized latency row")
        return counts, latency

    def report(self) -> dict:
        """Only logical feature payload sizes, not process RSS or real file size."""
        return {
            "coordinate_count": self.source.width,
            "tick_count": self.source.tick_count,
            "integer_payload_bytes": len(self.count_payload) + len(self.code_payload),
            "logical_original_fp32_count_code_bytes": 8 * self.source.width,
            "logical_provenance_binding_bytes": len(self.source._binding()),
            "digest_hex_chars": len(self.sha256),
            "reconstructs_full_raster": False,
        }

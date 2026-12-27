"""Объёмная передача (§II.3.2): NO-поле, 2-AG, H₂S→D-серин.

NO: газ, диффундирует от источника ~100 мкм за ~1 с; действует на все
синапсы в радиусе (гетеросинаптическая LTP — несвязанные синапсы
потенцируются «попутно»). Модель: источники — постсинаптические
нейроны с высоким Ca2+; поле — сумма функций Грина
  G(r,t) = exp(-r²/4Dt)/(4πDt)^{3/2} · exp(-t/τ_NO)

2-AG: ретроградный эндоканнабиноид (синтез по пост-Ca2+, супрессия
пресинаптического высвобождения P_release) + механизм «выталкивания
аттрактора»: длительная активность → усталость → выброс из аттрактора
(инсомния-свидетель при гиперактивации).

H₂S → D-серин → NMDA: астроглиальный путь; H₂S повышает доступность
ко-агониста NMDA (усиливает FB-пластичность при стрессе).
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from .modulators import _finite_real

import torch


class VolumeTransmission:
    """Поля NO/2-AG/H2S по нейронам (позиция = индекс; радиус в соседях)."""

    def __init__(self, n: int, no_tau: float = 1000.0,
                 no_d: float = 0.33, radius: int = 16,
                 h2s_tau: float = 60000.0,
                 ltp_field_mode: str = "peak_normalized",
                 no_hill_k: float = 0.05,
                 no_hill_n: float = 1.0):
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError("n must be a positive integer")
        if not isinstance(radius, int) or isinstance(radius, bool) or radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        if ltp_field_mode not in ("peak_normalized", "hill"):
            raise ValueError(f"Unknown ltp_field_mode: {ltp_field_mode!r}")
        if (isinstance(no_hill_k, bool) or not isinstance(no_hill_k, (int, float))
                or not math.isfinite(float(no_hill_k)) or float(no_hill_k) <= 0.0):
            raise ValueError("no_hill_k must be finite and positive")
        if (isinstance(no_hill_n, bool) or not isinstance(no_hill_n, (int, float))
                or not math.isfinite(float(no_hill_n)) or float(no_hill_n) <= 0.0):
            raise ValueError("no_hill_n must be finite and positive")
        no_tau = float(no_tau)
        no_d = float(no_d)
        h2s_tau = float(h2s_tau)
        if not math.isfinite(no_tau) or no_tau <= 0.0:
            raise ValueError("no_tau must be finite and positive")
        if not math.isfinite(no_d) or no_d <= 0.0:
            raise ValueError("no_d must be finite and positive")
        if not math.isfinite(h2s_tau) or h2s_tau <= 0.0:
            raise ValueError("h2s_tau must be finite and positive")
        self.n = n
        self.ltp_field_mode = ltp_field_mode
        self.no_hill_k = float(no_hill_k)
        self.no_hill_n = float(no_hill_n)
        self.no = torch.zeros(n)          # NO-поле по позициям
        self.h2s = torch.zeros(n)         # H2S-поле
        self.ecb_field = torch.zeros(n)   # локальный 2-AG
        self.tau_no, self.d_no = no_tau, no_d
        self.radius = radius
        self.tau_h2s = h2s_tau
        # Ядро диффузии: G(Δr) ~ exp(-Δr²/(4Dt))
        kr = torch.arange(-radius, radius + 1, dtype=torch.float32)
        denominator = 4.0 * no_d * 50.0
        # The zero-radius sample must remain one even if the configured
        # positive diffusion coefficient underflows in the FP32 kernel.
        # For a subnormal denominator, construct in FP64 before narrowing.
        # The normal/default kernel uses the historical FP32 arithmetic.
        if denominator < torch.finfo(torch.float32).tiny:
            distance = kr.double()
            self.kernel = torch.exp(-distance.pow(2) / denominator).float()
        else:
            self.kernel = torch.exp(-kr.pow(2) / denominator)
        self.kernel /= self.kernel.sum()
        if not bool(torch.isfinite(self.kernel).all()):
            raise ValueError("NO diffusion kernel must be finite")
        # Усталость аттрактора (2-AG ejection)
        self.attract_dur = torch.zeros(n)
        self.last_eject = torch.zeros(n)

    @staticmethod
    def _use_packed_checks(device) -> bool:
        return torch.device(device).type == "cuda"

    @staticmethod
    def _cpu_minmax(value: torch.Tensor) -> tuple[float, float]:
        # A nonempty dense real tensor is finite iff both extrema are finite.
        # PyTorch aminmax propagates NaN. Avoid multiple full-field masks and
        # reductions on the CPU path, which already performs host decisions.
        low, high = torch.aminmax(value)
        return float(low), float(high)

    def _matched_batch_state(self, batch: int, *, device, dtype,
                             clock_bounds=None) -> dict[str, torch.Tensor]:
        """Validate and expand candidate fields; never merge trajectories."""
        matched = {}
        packed = self._use_packed_checks(device)
        pending = []
        def check(flag, message):
            if packed:
                pending.append((flag, message))
            elif bool(flag):
                raise ValueError(message)
        def check_values(value, name):
            high_bound = 2.0 if name == "ecb_field" else 1.0 if name == "last_eject" else None
            if not packed and value.device.type == "cpu" and value.layout == torch.strided:
                low, high = self._cpu_minmax(value)
                if not (math.isfinite(low) and math.isfinite(high)):
                    raise ValueError(f"invalid {name} state: values must be finite")
                if low < 0.0:
                    raise ValueError(f"invalid {name} state: values must be nonnegative")
                if high_bound is not None and high > high_bound:
                    raise ValueError(f"invalid {name} state: values must be in [0, {int(high_bound)}]")
                return low, high
            else:
                check((~torch.isfinite(value).all()).to(device), f"invalid {name} state: values must be finite")
                check((value < 0.0).any().to(device), f"invalid {name} state: values must be nonnegative")
                if high_bound is not None:
                    check((value > high_bound).any().to(device), f"invalid {name} state: values must be in [0, {int(high_bound)}]")
        for name in ("no", "h2s", "ecb_field", "attract_dur", "last_eject"):
            raw = getattr(self, name)
            if not isinstance(raw, torch.Tensor):
                raise ValueError(f"invalid {name} state: expected a tensor")
            if not raw.is_floating_point():
                raise ValueError(f"invalid {name} state: expected floating point")
            if raw.ndim not in (1, 2) or raw.shape[-1] != self.n:
                raise ValueError(
                    f"invalid {name} state shape {tuple(raw.shape)}; expected [N] or [B, N] "
                    f"with N={self.n}"
                )
            # A narrowing conversion can hide a tiny negative or over-bound
            # restored value (e.g. negative FP64 becomes FP16 signed zero).
            # Validate the original values too, only when dtype changes;
            # keep pending flags on the consumer device for packed checking.
            # Fatigue time is a physical elapsed counter, not a
            # concentration. BF16 stalls at 256 consecutive 1ms increments
            # and FP16 at 2048. Keep this one field at least FP32, and do
            # not narrow an existing wider elapsed counter on a dtype change.
            field_dtype = (torch.promote_types(torch.promote_types(dtype, torch.float32), raw.dtype)
                           if name == "attract_dur" else dtype)
            if raw.dtype != field_dtype and raw.numel() > 0:
                check_values(raw, name)
            value = raw.to(device=device, dtype=field_dtype)
            if value.ndim == 1:
                if batch == 1:
                    value = value.contiguous()
                else:
                    value = value.unsqueeze(0).expand(batch, -1).clone()
            elif value.ndim == 2 and value.shape[0] == 1 and batch > 1:
                value = value.expand(batch, -1).clone()
            elif value.ndim == 2 and value.shape[0] != batch:
                raise ValueError(
                    "VolumeTransmission cannot collapse or merge independent trajectories; "
                    f"state batch={value.shape[0]}, input batch={batch}"
                )
            elif value.ndim != 2:
                raise ValueError(f"invalid {name} state rank {value.ndim}")
            extrema = check_values(value, name)
            if name == "attract_dur" and clock_bounds is not None and extrema is not None:
                clock_bounds.append(extrema[1])
            if batch == 1 and value.ndim == 2:
                value = value[0]
            matched[name] = value
        if pending:
            flags = torch.stack([f for f, _ in pending]).detach().cpu().tolist()
            for failed, (_, message) in zip(flags, pending):
                if failed:
                    raise ValueError(message)
        return matched

    def _match_batch_state(self, batch: int, *, device, dtype) -> None:
        """Validate and expand every field atomically; never merge trajectories."""
        matched = self._matched_batch_state(batch, device=device, dtype=dtype)
        for name, value in matched.items():
            setattr(self, name, value)

    def _kernel_admission(self, consumer_device, packed: bool):
        """The native source stencil has finite nonnegative unit mass.

        Validate the raw stored stencil even on silent ticks: output clipping,
        old NO, zero padding and a receiving dtype can conceal corrupt mass.
        Do not silently normalize a restored/replaced kernel. A float32
        constructor can be narrowed; allow its small representational error.
        Return flags for the existing packed CUDA admission when possible.
        """
        w = self.kernel
        if (type(self.radius) is not int or self.radius < 0
                or not isinstance(w, torch.Tensor) or w.layout != torch.strided
                or not w.is_floating_point() or w.ndim != 1
                or w.numel() != 2 * self.radius + 1):
            raise ValueError("invalid NO kernel geometry or dtype")
        tolerance = max(1e-6, 2.0 * torch.finfo(w.dtype).eps)
        if w.device.type != "cuda":
            # Non-CUDA backends need not support a double reduction; the
            # small raw stencil is validated on CPU without narrowing it.
            w = w.detach().cpu()
            low, high = self._cpu_minmax(w)
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError("NO kernel must be finite")
            if low < 0.0:
                raise ValueError("negative field from invalid NO kernel")
            mass = float(w.sum(dtype=torch.float64))
            if not math.isfinite(mass) or abs(mass - 1.0) > tolerance:
                raise ValueError("NO kernel must have unit mass")
            return ()
        flags = (~torch.isfinite(w).all(), (w < 0.0).any(),
                 (w.sum(dtype=torch.float64) - 1.0).abs() > tolerance)
        if packed and w.device == consumer_device:
            return flags
        self._check_kernel_flags(torch.stack(flags).detach().cpu().tolist())
        return ()

    @staticmethod
    def _check_kernel_flags(flags):
        for bad, message in zip(flags, ("NO kernel must be finite",
                            "negative field from invalid NO kernel",
                            "NO kernel must have unit mass")):
            if bad:
                raise ValueError(message)

    @staticmethod
    def _batched(value: torch.Tensor) -> torch.Tensor:
        return value.unsqueeze(0) if value.ndim == 1 else value

    @staticmethod
    def _decay_source(dt: float, tau: float) -> tuple[float, float]:
        ratio = dt / tau
        decay = math.exp(-ratio)
        # expm1 avoids cancellation for configured very slow species or very
        # short physical steps. Retain the historical normal-step rounding.
        source = -math.expm1(-ratio) if ratio < 1e-8 else 1.0 - decay
        return decay, source

    @staticmethod
    def _source_integral(dt: float, tau: float, source_fraction: float) -> float:
        ratio = dt / tau
        # The exact integral is dt in the zero-ratio limit, even if dt/tau
        # itself underflowed. For small nonzero ratios this also avoids any
        # transfer of an unrepresentably large tau into a low precision tensor.
        if ratio < 1e-8:
            return dt if ratio == 0.0 else dt * (source_fraction / ratio)
        return tau * source_fraction

    # ------------------------------------------------------------------
    def step(self, ca: torch.Tensor, spikes: torch.Tensor,
             dt_ms: float = 1.0, *, source_zones: tuple[int, ...] | None = None,
             source_zone_width: int | None = None) -> torch.Tensor:
        """Integrate full physical fields; optionally provide compact CPU sources.

        ``source_zones`` describes observed equal-width physical zones, not
        a new diffusion geometry. Unlisted zones have zero drive but all five
        persistent fields still advance. The detached compact port is limited
        to CPU FP32 single-sample, contiguous 32-cell-aligned zones; other
        cases require the established dense entry point. No precision switch.
        """
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return self.no
        # Kinetics may be restored or edited independently of construction.
        # A negative time constant is active exponential growth, not decay.
        for name in ("tau_no", "tau_h2s"):
            if _finite_real(name, getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not isinstance(ca, torch.Tensor) or not isinstance(spikes, torch.Tensor):
            raise ValueError("ca and spikes must be tensors")
        if ca.ndim == 1:
            ca = ca.unsqueeze(0)
        if spikes.ndim == 1:
            spikes = spikes.unsqueeze(0)
        compact = source_zones is not None
        if compact != (source_zone_width is not None):
            raise ValueError("compact source zones and width must be declared together")
        if (ca.ndim != 2 or spikes.ndim != 2 or ca.shape != spikes.shape
                or (not compact and ca.shape[1] != self.n) or ca.shape[0] < 1):
            raise ValueError(f"ca and spikes must have matching [B, {self.n}] shapes")
        if (not ca.is_floating_point() or not spikes.is_floating_point()
                or ca.device != spikes.device or ca.dtype != spikes.dtype):
            raise ValueError("ca and spikes must share a floating dtype and device")
        if compact:
            width = source_zone_width
            if (type(width) is not int or width < 32 or width % 32 or self.n % width
                    or type(source_zones) is not tuple or not source_zones
                    or any(type(z) is not int or not 0 <= z < self.n // width for z in source_zones)
                    or len(set(source_zones)) != len(source_zones)
                    or ca.shape != (1, width * len(source_zones))
                    or ca.device.type != "cpu" or ca.dtype != torch.float32
                    or type(ca) is not torch.Tensor or type(spikes) is not torch.Tensor
                    or ca.layout != torch.strided or spikes.layout != torch.strided
                    or not ca.is_contiguous() or not spikes.is_contiguous()
                    or ca.requires_grad or spikes.requires_grad or ca.is_neg() or spikes.is_neg()
                    or self.n > 16384):
                raise ValueError("compact sources require explicit aligned CPU FP32 single-sample geometry")
            indices = torch.tensor(source_zones, device=ca.device, dtype=torch.long)

            def expand_sources(values):
                full = values.new_zeros(1, self.n // width, width)
                full.index_copy_(1, indices, values.reshape(1, -1, width))
                return full.flatten(1)
        packed = self._use_packed_checks(ca.device)
        kernel_flags = self._kernel_admission(ca.device, packed)
        small_limit = 2.0 * torch.finfo(ca.dtype).eps
        if packed:
            (invalid_finite, invalid_ca, invalid_spikes, emits_no, tiny_ca,
             tiny_spikes, *kernel_receipt) = torch.stack((
                ~(torch.isfinite(ca).all() & torch.isfinite(spikes).all()),
                (ca < 0.0).any(), ((spikes < 0.0) | (spikes > 1.0)).any(),
                (ca > 0.5).any(),
                ((ca > 0.0) & (ca < small_limit)).any(),
                ((spikes > 0.0) & (spikes < small_limit)).any(),
                *kernel_flags,
            )).detach().cpu().tolist()
            if invalid_finite:
                raise ValueError("ca and spikes must be finite")
            if invalid_ca:
                raise ValueError("ca must be nonnegative")
            if invalid_spikes:
                raise ValueError("spikes must be in [0, 1]")
            self._check_kernel_flags(kernel_receipt)
        elif ca.device.type == "cpu" and ca.layout == spikes.layout == torch.strided:
            ca_min, ca_max = self._cpu_minmax(ca)
            spike_min, spike_max = self._cpu_minmax(spikes)
            if not all(math.isfinite(x) for x in (ca_min, ca_max, spike_min, spike_max)):
                raise ValueError("ca and spikes must be finite")
            if ca_min < 0.0:
                raise ValueError("ca must be nonnegative")
            if spike_min < 0.0 or spike_max > 1.0:
                raise ValueError("spikes must be in [0, 1]")
            emits_no = ca_max > 0.5
            # Extrema often prove no small positive source, e.g. binary
            # spikes. If not, defer the exact collapsed-source predicate
            # to the computed source. No additional device transfer.
            tiny_ca = ca_min < small_limit and ca_max > 0.0
            tiny_spikes = spike_min < small_limit and spike_max > 0.0
        else:
            if not bool(torch.isfinite(ca).all()) or not bool(torch.isfinite(spikes).all()):
                raise ValueError("ca and spikes must be finite")
            if bool((ca < 0.0).any()):
                raise ValueError("ca must be nonnegative")
            if bool(((spikes < 0.0) | (spikes > 1.0)).any()):
                raise ValueError("spikes must be in [0, 1]")
            emits_no = None
            tiny_ca = bool(((ca > 0.0) & (ca < small_limit)).any())
            tiny_spikes = bool(((spikes > 0.0) & (spikes < small_limit)).any())
        clock_bounds = [] if ca.device.type == "cpu" and not packed else None
        matched = self._matched_batch_state(
            ca.shape[0], device=ca.device, dtype=ca.dtype, clock_bounds=clock_bounds)
        src = ca                         # [B,N], never average independent organisms
        spike_rate = spikes
        # Источник NO при Ca2+ > порога; диффузия свёрткой + распад
        no_decay, no_source_fraction = self._decay_source(dt, self.tau_no)
        no_drive_integral = self._source_integral(dt, self.tau_no, no_source_fraction)
        no_state = self._batched(matched["no"])
        no = no_state * no_decay
        emit_mask = src > 0.5 if emits_no is None else None
        has_emission = bool(emit_mask.any()) if emits_no is None else emits_no
        if has_emission:
            # No emission needs neither a cast/multiply nor a convolution.
            if emit_mask is None:
                emit_mask = src > 0.5
            emit = emit_mask.to(src.dtype) * src
            if compact:
                # Expand BEFORE convolution, including zeros at inactive-zone
                # addresses. Packed adjacency must never become physical adjacency.
                emit = expand_sources(emit)
            # A caller's AMP policy must not round FP32 diffusion before
            # integrating the physical NO concentration. Explicit lower-
            # precision inputs still follow their existing dtype policy.
            device_type = emit.device.type
            isolate_amp = (emit.dtype == torch.float32 and device_type in ("cpu", "cuda")
                           and torch.is_autocast_enabled(device_type))
            with torch.autocast(device_type, enabled=False) if isolate_amp else nullcontext():
                conv = torch.nn.functional.conv1d(
                    emit.unsqueeze(1), self.kernel.to(emit).view(1, 1, -1),
                    padding=self.radius).squeeze(1)
            no = no + conv * no_drive_integral
        # H₂S: медленное накопление от активности (астроцитарное)
        h2s_decay, h2s_source_fraction = self._decay_source(dt, self.tau_h2s)
        h2s_source = spike_rate * 0.001
        ratio = dt / self.tau_h2s
        # A scalar outside the opmath range, or the materialized pre-fraction
        # product, can overflow even though the held integral is representable.
        # Use the same ordinary operation order. Only exceptional kinetics
        # need a wide candidate, and finite legacy materializations stay exact.
        info = torch.finfo(spike_rate.dtype)
        opmath_max = torch.finfo(torch.float64 if spike_rate.dtype == torch.float64
                                 else torch.float32).max
        exceptional = self.tau_h2s > min(info.max * 500.0, opmath_max)
        integral = (self._source_integral(dt, self.tau_h2s, h2s_source_fraction)
                    if ratio < 1e-8 else None)
        scalar_overflow = (integral > opmath_max if integral is not None
                           else self.tau_h2s > opmath_max)
        if not scalar_overflow:
            if integral is not None:
                h2s_source = h2s_source * integral
            else:
                h2s_source = h2s_source * self.tau_h2s * h2s_source_fraction
        if exceptional or scalar_overflow:
            stable_integral = self._source_integral(
                dt, self.tau_h2s, -math.expm1(-ratio))
            wide = (spike_rate.double() * (0.001 * stable_integral)).to(spike_rate.dtype)
            h2s_source = (wide if scalar_overflow else
                           torch.where(torch.isfinite(h2s_source), h2s_source, wide))
        if tiny_spikes:
            # Tiny FP16 (or subnormal FP32/64) spikes can round to zero
            # after *0.001 even though the held integral is representable.
            # Only repair a lost positive source; every other legacy value
            # stays identical. Packed CUDA already knows the input predicate.
            lost = (h2s_source == 0) & (spike_rate > 0.0) & (spike_rate < small_limit)
            if packed or bool(lost.any()):
                integral = self._source_integral(dt, self.tau_h2s, h2s_source_fraction)
                restored = (spike_rate.double() * (0.001 * integral)).to(spike_rate.dtype)
                h2s_source = torch.where(lost, restored, h2s_source)
        if compact:
            h2s_source = expand_sources(h2s_source)
        h2s = self._batched(matched["h2s"]) * h2s_decay + h2s_source
        # 2-AG: ретроградная супрессия — высокий Ca2+ → синтез
        ecb_tau = 10000.0
        ecb_decay, ecb_source_fraction = self._decay_source(dt, ecb_tau)
        baseline = torch.sigmoid(torch.full_like(src, -4.0))
        ecb_rate = (torch.sigmoid((src - 0.5) * 8.0) - baseline).clamp_min(0.0) * 0.02
        ecb_source = (ecb_rate * self._source_integral(dt, ecb_tau, ecb_source_fraction)
                      if dt / ecb_tau < 1e-8 else ecb_rate * ecb_tau * ecb_source_fraction)
        if tiny_ca:
            # Stable logistic difference around Ca=0, avoiding subtraction
            # of almost equal sigmoids and early low-precision underflow.
            # sigma(-4+d)-sigma(-4)=b(1-b)expm1(d)/(1+b*expm1(d)).
            lost = (ecb_source == 0) & (src > 0.0) & (src < small_limit)
            if packed or bool(lost.any()):
                d = torch.where(lost, src, torch.zeros_like(src)).double() * 8.0
                exp_delta = torch.expm1(d)
                b = 1.0 / (1.0 + math.exp(4.0))
                integral = self._source_integral(dt, ecb_tau, ecb_source_fraction)
                coeff = 0.02 * integral * b * (1.0 - b)
                restored = (exp_delta * (coeff / (1.0 + b * exp_delta))).to(src.dtype)
                ecb_source = torch.where(lost, restored, ecb_source)
        if compact:
            ecb_source = expand_sources(ecb_source)
        ecb_field = self._batched(matched["ecb_field"]) * ecb_decay + ecb_source
        ecb_field.clamp_(0.0, 2.0)
        # Fatigue threshold is elapsed active time in milliseconds, not calls.
        previous_duration = self._batched(matched["attract_dur"])
        active = spike_rate > 0.5
        if compact:
            active = expand_sources(active)
        advanced_duration = previous_duration + dt
        # A positive physical active interval must not silently stall even
        # in the minimum FP32 counter (or a restored FP64 counter).
        # Candidate check is included in the existing precommit host read.
        # On CPU the already validated counter maximum gives a conservative
        # spacing bound for every nonnegative counter. Two spacings of
        # margin also cover rounding the scalar dt to the counter dtype.
        # Ordinary ms-scale steps need no additional full-field scan.
        if clock_bounds:
            info = torch.finfo(previous_duration.dtype)
            spacing_bound = max(clock_bounds[0] * info.eps, info.tiny * info.eps)
            guaranteed = dt > 2.0 * spacing_bound
        else:
            guaranteed = False
        clock_progress = True if guaranteed else ((~active) | (advanced_duration > previous_duration)).all()
        attract_dur = torch.where(active, advanced_duration,
                                  torch.zeros_like(previous_duration))
        eject = (attract_dur > 200.0).to(ecb_field.dtype) * ecb_field
        last_eject = eject.clamp(0.0, 1.0)
        if packed or bool(eject.any()):
            attract_dur *= (1.0 - last_eject.to(attract_dur))
        candidates = dict(no=no, h2s=h2s, ecb_field=ecb_field,
                          attract_dur=attract_dur, last_eject=last_eject)
        # Finite external inputs can still overflow the representable dtype
        # (e.g. high-Ca NO drive). Validate computed fields before committing
        # any of them or their expanded batch geometry. One device reduction.
        # Concentrations are also nonnegative. A malformed restored
        # diffusion stencil used to produce finite negative NO, which
        # was committed and only rejected on the following call.
        if src.device.type == "cpu" and not packed:
            extrema = [self._cpu_minmax(value) for value in candidates.values()]
            finite = all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in extrema)
            nonnegative = all(lo >= 0.0 for lo, _ in extrema)
        else:
            finite, nonnegative, clock_progress = torch.stack((
                torch.stack([torch.isfinite(v).all() for v in candidates.values()]).all(),
                torch.stack([(v >= 0.0).all() for v in candidates.values()]).all(),
                clock_progress,
            )).detach().cpu().tolist()
        if not finite:
            raise ValueError("volume integration produced a nonfinite field")
        if not nonnegative:
            raise ValueError("volume integration produced a negative field")
        if not bool(clock_progress):
            raise ValueError("active fatigue duration cannot advance its represented clock")
        for name, value in candidates.items():
            setattr(self, name, value[0] if ca.shape[0] == 1 else value)
        return self.no

    def ltp_field(self) -> torch.Tensor:
        """Поле гетеросинаптической LTP: peak-нормированный (legacy) или абсолютный Hill NO."""
        mode = str(getattr(self, "ltp_field_mode", "peak_normalized"))
        if mode == "hill":
            k = float(getattr(self, "no_hill_k", 0.05))
            n = float(getattr(self, "no_hill_n", 1.0))
            no_pos = self.no.clamp_min(0.0)
            if n == 1.0:
                return (no_pos / (no_pos + k)).clamp(0.0, 1.0)
            ratio = (no_pos / k).pow(n)
            return torch.where(
                torch.isfinite(ratio), ratio / (1.0 + ratio), torch.ones_like(ratio)
            ).clamp(0.0, 1.0)
        if mode != "peak_normalized":
            raise ValueError(f"Unknown ltp_field_mode: {mode!r}")
        if self.no.ndim == 1:
            return (self.no / self.no.max().clamp(min=1e-6)).clamp(0.0, 1.0)
        maxima = self.no.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        return (self.no / maxima).clamp(0.0, 1.0)

    def zone_fields(self, offset: int, length: int) -> dict[str, torch.Tensor]:
        """Возвращает срезы полей NO, 2-AG, H2S и выталкивания аттрактора для зоны."""
        if (not isinstance(offset, int) or isinstance(offset, bool)
                or not isinstance(length, int) or isinstance(length, bool)
                or offset < 0 or length < 0 or offset + length > self.n):
            raise ValueError("zone offset/length must select a range inside the field")
        sl = slice(offset, min(self.n, offset + length))
        no_norm = self.ltp_field()[..., sl]
        ecb = self.ecb_field[..., sl]
        h2s = self.h2s[..., sl]
        last_eject = getattr(self, "last_eject", None)
        if last_eject is None:
            last_eject = torch.zeros(self.n)
        ej = last_eject[..., sl]
        return {
            "no_ltp": no_norm,
            "ecb": ecb,
            "h2s": h2s,
            "eject": ej,
        }

    def cortical_actuator_fields(self, n_zones: int, zone_width: int):
        """Normalize NO once, then return independent per-zone LTP vectors.

        The ejection slices retain their original view semantics. NO slices
        are cloned to avoid sharing mutable actuator storage between zones.
        This method does not retain a normalization cache across ticks.
        """
        if (type(n_zones) is not int or type(zone_width) is not int
                or n_zones <= 0 or zone_width <= 0 or n_zones * zone_width != self.n):
            raise ValueError("zone layout must exactly partition the volume field")
        normal = self.ltp_field()
        eject = getattr(self, "last_eject", None)
        if eject is None:
            eject = torch.zeros(self.n)
        return tuple((normal[..., cid * zone_width:(cid + 1) * zone_width].clone(),
                      eject[..., cid * zone_width:(cid + 1) * zone_width])
                     for cid in range(n_zones))

    def cortical_h2s_occupancies(self, n_zones: int, zone_width: int) -> tuple[float, ...]:
        """Mean of bounded local H2S occupancy H/(1+H) in each zone.

        Integrated life has one trajectory. Do not mix independent batches.
        The half-saturation is one model concentration unit, not a measured
        biological concentration. No field update or inter-zone averaging.
        """
        if (type(n_zones) is not int or type(zone_width) is not int
                or n_zones <= 0 or zone_width <= 0 or n_zones * zone_width != self.n):
            raise ValueError("zone layout must exactly partition the H2S field")
        h = self.h2s
        if (not isinstance(h, torch.Tensor) or not h.is_floating_point()
                or tuple(h.shape) not in ((self.n,), (1, self.n))):
            raise ValueError("integrated H2S requires one full-volume trajectory")
        # Group bounds and output in one host read. Use the existing model
        # field, not a new accumulator or source term.
        occupancy = (h / (1.0 + h)).reshape(n_zones, zone_width).mean(dim=1)
        guards = torch.stack((~torch.isfinite(h).all(), (h < 0).any())).to(occupancy)
        values = torch.cat((occupancy, guards)).detach().cpu().tolist()
        if any(values[-2:]) or any(not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in values[:-2]):
            raise ValueError("H2S concentration and occupancy must be finite and nonnegative")
        return tuple(float(v) for v in values[:-2])

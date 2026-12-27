"""Синапс трёхфакторного обучения (§1.3).

Правило Urbanczik-Senn + модуляторный фактор:

  dw_ij/dt = η · f_mod(M) · [S_i - φ(V*_D,i)] · x_j
  θ_m(t)   = θ_0 + γ_GC[GC] + γ_E2[E2] + γ_H2S[H2S] + γ_Zn[Zn2+] + γ_Mg[Mg2+]

  f_mod = (α_DA[DA] + β_NE[NE])·(1 - κ_eCB[2-AG])·Φ_CORT
          ·H(E-θ_E)·H(θ_S - S)

θ_m — метапластический порог BCM с химическими членами:
глюкокортикоиды закрывают окно пластичности, эстрадиол/H2S/Zn/Mg
модулируют его. Хранится как O(1) буфер на синапс — третий фактор
единообразен, не N×M.

Eligibility-экспонента: z_pre/z_post — O(N) следы (Izhikevich 2007);
произведение x_j·err_i вычисляется внешним произведением только по
активным маскам — разреженный путь.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
import math
from typing import Dict, List, Optional, Tuple
import weakref

import torch

from ..config import USSynapseCfg
from .local_credit_hooks import before as _lsc_before, after as _lsc_after


def _saturating_increment_(counter: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Count eligible events without wrapping at the stored integer ceiling.

    Mask out saturated entries *before* adding so int16 arithmetic cannot
    overflow. Preserve the existing dtype, shape, and inactive counter bytes.
    """
    eligible = counter < torch.iinfo(counter.dtype).max
    if mask is not None:
        eligible.logical_and_(mask)
    counter.add_(eligible.to(counter.dtype))
    return counter


# Кэш float32-маски синапса живёт ВНЕ экземпляра: любое поле объекта
# попадает в runtime-снимок состояния, а кэш с маской внутри снимка ломал
# сравнение деревьев состояний. WeakKeyDictionary не мешает сборке мусора.
_MASK_FLOAT_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

# Буфер матрицы затухания гетеросинтического следа (вне объекта — чтобы не
# попасть в runtime-снимок состояния).
_HET_DECAY_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_HET_VALIDATED_TAU: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

# Буфер эффективного веса синапса (вне объекта по той же причине).
_W_EFF_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_BRANCH_SPANS = weakref.WeakKeyDictionary()
_BRANCH_CSR_GPU = weakref.WeakKeyDictionary()
_MASK_INDICES = weakref.WeakKeyDictionary()

# Existing sparse-forward tolerance, now named so its approximation contract
# is explicit and shared by the dense active-column shortcut and PDSR.
SPARSE_INPUT_THRESHOLD = 1e-6


def _elapsed_time(dt: float, *, name: str = "dt") -> float:
    """Validate elapsed biological time before it reaches decay equations."""
    value = float(dt)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return value


def _exp_decay(dt: float, tau: float, *, name: str) -> float:
    """Continuous-time exponential retention, shared by all trace paths."""
    tau_value = float(tau)
    if not math.isfinite(tau_value) or tau_value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {tau_value!r}")
    return math.exp(-dt / tau_value)


def _batch_mean(values: torch.Tensor, width: int, *, name: str) -> torch.Tensor:
    """Accept one feature vector or a non-empty [batch, features] tensor."""
    if values.ndim == 1:
        if values.shape[0] != width:
            raise ValueError(f"{name} must have width {width}, got {tuple(values.shape)}")
        return values
    if values.ndim == 2 and values.shape[0] > 0 and values.shape[1] == width:
        return values.mean(dim=0)
    raise ValueError(
        f"{name} must have shape [{width}] or [batch, {width}], got {tuple(values.shape)}"
    )


def _batch_rows(values: torch.Tensor, width: int, *, name: str) -> torch.Tensor:
    """Return one sample axis without mixing independent examples."""
    if values.ndim == 1:
        if values.shape[0] != width:
            raise ValueError(f"{name} must have width {width}, got {tuple(values.shape)}")
        return values.unsqueeze(0)
    if values.ndim == 2 and values.shape[0] > 0 and values.shape[1] == width:
        return values
    raise ValueError(
        f"{name} must have shape [{width}] or [batch, {width}], got {tuple(values.shape)}"
    )



def _require_real_payload(value: torch.Tensor, *, name: str) -> None:
    if (not isinstance(value, torch.Tensor) or value.is_complex()
            or value.layout != torch.strided):
        raise ValueError(f"{name} must be a dense real tensor")


def _require_finite_payloads(named_values) -> None:
    """Check related physical event receipts in one host read per device."""
    groups = {}
    for name, value in named_values:
        _require_real_payload(value, name=name)
        groups.setdefault(value.device, []).append((name, value))
    for group in groups.values():
        finite = torch.stack([torch.isfinite(value).all()
                              for _, value in group]).cpu().tolist()
        for (name, _), good in zip(group, finite):
            if not good:
                raise ValueError(f"{name} must contain only finite values")


# ── Ограниченный квантиль ──────────────────────────────────────────────────────
# torch.quantile сортирует ВСЕ переданные значения. На матрице 8192×11377 это
# ~93 млн элементов: сортировка плюс её временный массив давали «bad allocation»
# при инициализации организма (16 столбцов × сортировка 93M). Оценка квантиля по
# равномерной подвыборке фиксированного размера сохраняет смысл (порог по
# распределению весов), но память и время ограничены. Подвыборка детерминированная
# (без RNG), поэтому порог воспроизводим.
QUANTILE_MAX_SAMPLES = 250_000


def bounded_quantile(values: torch.Tensor, q: float,
                     max_samples: int = QUANTILE_MAX_SAMPLES) -> float:
    """Квантиль по ограниченной детерминированной подвыборке."""
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    values = values.detach()
    n = int(values.numel())
    if n == 0:
        return 0.0
    if n <= max_samples:
        sample = values.reshape(-1)
    else:
        index = torch.linspace(0, n - 1, max_samples,
                               device=values.device, dtype=torch.float64).round().long()
        if values.is_contiguous():
            sample = values.view(-1).index_select(0, index)
        else:
            # Convert logical row-major offsets to coordinates. Gather only
            # sampled values, avoiding a full contiguous copy of a strided view.
            coordinates = []
            remaining = index
            for width in reversed(values.shape):
                coordinates.append(remaining.remainder(width))
                remaining = torch.div(remaining, width, rounding_mode="floor")
            sample = values[tuple(reversed(coordinates))]
    return float(torch.quantile(sample, q).item())


def _gather_logical_flat(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather row-major logical offsets without flattening strided storage."""
    if values.is_contiguous():
        return values.view(-1).index_select(0, indices)
    coordinates = []
    remaining = indices
    for width in reversed(values.shape):
        coordinates.append(remaining.remainder(width))
        remaining = torch.div(remaining, width, rounding_mode="floor")
    return values[tuple(reversed(coordinates))]


def _bounded_masked_sample(values: torch.Tensor, mask: torch.Tensor,
                           max_samples: int):
    """Preserve the existing deterministic masked sampling policy."""
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    values, mask = values.detach(), mask.detach()
    n = values.numel()
    if n != mask.numel():
        raise ValueError("values and mask must have the same number of elements")
    if values.device != mask.device:
        raise ValueError("values and mask must be on the same device")
    if n == 0:
        return None
    # Keep the existing fast reduction for boolean masks. For other dtypes,
    # count nonzero entries without allocating a full boolean conversion.
    active_count = int((mask.sum() if mask.dtype == torch.bool
                        else torch.count_nonzero(mask)).item())
    if active_count == 0:
        return None
    if active_count <= max_samples:
        if values.is_contiguous() and mask.is_contiguous() and mask.dtype == torch.bool:
            sample = values.view(-1)[mask.view(-1)].abs()
        elif (type(values) is torch.Tensor and type(mask) is torch.Tensor
              and values.device.type == "cpu" and values.shape == mask.shape
              and 1 <= mask.ndim <= 3 and values.layout == torch.strided
              and values.dtype in (torch.float32,torch.float64,torch.complex64,torch.complex128)
              and mask.layout == torch.strided and mask.dtype in (
                  torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
                  torch.int64, torch.float16, torch.bfloat16, torch.float32,
                  torch.float64, torch.complex64, torch.complex128)):
            # Nonzero coordinates are logical row-major and sorted by the
            # last index fastest. The active count is already bounded, so
            # gather only real selected entries, not coordinates for every
            # logical cell of a strided mask. Keep different-shape, unusual
            # dtype/layout and accelerator cases on the original path.
            sample = values[mask.nonzero(as_tuple=True)].abs()
        else:
            parts = []
            for start in range(0, n, max_samples):
                indices = torch.arange(start, min(n, start + max_samples),
                                       device=mask.device)
                selected = indices[_gather_logical_flat(mask, indices).bool()]
                if selected.numel():
                    parts.append(_gather_logical_flat(values, selected).abs())
            sample = torch.cat(parts)
    else:
        stride = max(1, math.ceil(n / max_samples))
        indices = torch.arange(0, n, stride, device=mask.device)[:max_samples]
        selected = indices[_gather_logical_flat(mask, indices).bool()]
        sample = _gather_logical_flat(values, selected).abs()
        if sample.numel() == 0:
            for start in range(0, n, max_samples):
                indices = torch.arange(start, min(n, start + max_samples),
                                       device=mask.device)
                selected = indices[_gather_logical_flat(mask, indices).bool()]
                if selected.numel():
                    sample = _gather_logical_flat(values, selected).abs()
                    break
    return sample


def bounded_masked_quantile(values: torch.Tensor, mask: torch.Tensor, q: float,
                            max_samples: int = QUANTILE_MAX_SAMPLES) -> float:
    sample = _bounded_masked_sample(values, mask, max_samples)
    return 0.0 if sample is None else bounded_quantile(sample, q, max_samples=max_samples)


def bounded_masked_quantiles(values: torch.Tensor, mask: torch.Tensor, qs,
                             max_samples: int = QUANTILE_MAX_SAMPLES):
    """Share sampling and sorting for multiple thresholds, in input order."""
    qs = tuple(qs)
    if not qs:
        raise ValueError("at least one quantile is required")
    sample = _bounded_masked_sample(values, mask, max_samples)
    if sample is None:
        return tuple(0.0 for _ in qs)
    levels = torch.tensor(qs, dtype=sample.dtype, device=sample.device)
    return tuple(torch.quantile(sample, levels).tolist())


# Уровни структурного каркаса перинейрональной сети (Изъян 7 snnscience.docx §3.7)
SCAFFOLD_PLASTIC: int = 0   # Тонкие шипики: свободное обучение + SHY-даунскейлинг во сне
SCAFFOLD_SOFT: int = 1      # Незрелая PNN: ограничение скорости диффузии |Δw| <= v_max (Frischknecht 2009)
SCAFFOLD_HARD: int = 2      # Грибовидные шипики + зрелая PNN: Δw = 0, иммунитет к забыванию и прунингу


# Общий реестр неизменяемых внутриветочных ядер: ключ (n_pre, тип устройства).
# Хранится сильно (ядро больше нигде не удерживается), но с жёстким потолком,
# чтобы не расти при смене ширин входа между экспериментами.
_BRANCH_KERNELS: Dict[Tuple[int, str], torch.Tensor] = {}
# Public read-only diagnostics must never expose the actual training tensor.
# Retain shared identity for ordinary inspection, without sharing storage with
# native geometry. The additional matrix exists only for explicitly inspected
# widths/devices, not once per synapse.
_BRANCH_KERNEL_VIEWS: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_BRANCH_KERNELS_MAX = 16


def _branch_kernel(n_pre: int, device=None) -> torch.Tensor:
    """Гауссово внутриветочное ядро [n_pre, n_pre] по ширине и устройству.

    Ядро зависит только от ширины входа и устройства, поэтому живёт в общем
    реестре, а не копией в каждом синапсе: 48 синапсов держали 48 одинаковых
    матриц float32 (по 576 КБ при n_pre=384) и каждая попадала в runtime-снимок
    как «большой тензор». Рекуррентные синапсы с той же шириной теперь делят
    одну неизменяемую матрицу.
    """
    device = torch.device("cpu" if device is None else device)
    key = (int(n_pre), str(device))
    cached = _BRANCH_KERNELS.get(key)
    if cached is not None:
        return cached
    if len(_BRANCH_KERNELS) >= _BRANCH_KERNELS_MAX:
        _BRANCH_KERNELS.clear()
        _BRANCH_KERNEL_VIEWS.clear()
    if device.type != "cpu":
        # Legacy kernels were constructed on CPU before moving the organism.
        kernel = _branch_kernel(n_pre, "cpu").to(device=device)
        _BRANCH_KERNELS[key] = kernel
        return kernel
    idx = torch.arange(n_pre, dtype=torch.float32, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    kernel = torch.exp(-0.5 * (dist / 1.5) ** 2)
    kernel.fill_diagonal_(0.0)
    kernel = kernel / kernel.sum(dim=1, keepdim=True).clamp(min=1e-6)
    kernel.requires_grad_(False)
    _BRANCH_KERNELS[key] = kernel
    return kernel


def _branch_kernel_view(n_pre: int, device=None) -> torch.Tensor:
    """Return a shared, defensive diagnostic snapshot of deterministic geometry.

    Tensor version checks alone cannot detect writes via NumPy or `.data`.
    Compare the diagnostic bytes with the private source before reusing it.
    This inspection-only comparison never runs in the native credit path.
    """
    canonical = _branch_kernel(n_pre, device)
    key = (int(n_pre), str(canonical.device))
    cached = _BRANCH_KERNEL_VIEWS.get(key)
    if (cached is not None and cached[0] is canonical
            and torch.equal(cached[1].view(torch.int32), canonical.view(torch.int32))):
        return cached[1]
    with torch.inference_mode(False):
        snapshot = canonical.detach().clone()
    _BRANCH_KERNEL_VIEWS[key] = (canonical, snapshot)
    return snapshot


@dataclass
class SynOut:
    w_mean: float
    dw_mean: float
    ltp_mask: torch.Tensor   # гетеросинаптическая LTP (NO-окрестность)


class GenesisSynapse:
    # Тензоры, которые МЕНЯЮТСЯ в read-only оценке: их нельзя переиспользовать
    # в «лёгком» снимке — только клонировать. Замер (16.11, tools/probes/
    # mutation_probe.py): при генерации меняются ровно пять буферов синапса —
    # eligibility, tag, u_syn, spine_age, spine_health. Из них в прямом проходе
    # (w_eff = (w_slow + w_fast) * mask * u_syn * stp_gain) участвует u_syn.
    # Eligibility не влияет на прямой проход, но в интегрированном контуре
    # отдельный tick может обновить его до того, как локальный learning gate
    # закроется. Поэтому evaluation клонирует eligibility вместе с u_syn и
    # восстанавливает его транзакционно, не трактуя ожидаемую временную
    # динамику следа как порчу долговременного веса.
    evaluation_volatile_tensors = ("u_syn", "eligibility")

    """Двунаправленный синапс: двухскоростной вес (w_slow + w_fast) + следы
    + селективный холинергический тег (Genesis) + разреженный драйв (Spiker)."""

    def __init__(self, n_pre: int, n_post: int, cfg: USSynapseCfg,
                 name: str = "syn", seed: int = 0, init_scale: float = 0.4,
                 collect_telemetry: bool = False):
        self.cfg, self.name = cfg, name
        self.collect_telemetry = bool(collect_telemetry)
        self.externally_clocked: bool = False
        self.learning_enabled: bool = True
        self.n_pre, self.n_post = n_pre, n_post
        g = torch.Generator().manual_seed(seed)
        self.mask = (torch.rand(n_post, n_pre, generator=g) < cfg.density)
        polarity = 1.0 if cfg.sign == "exc" else -1.0
        # Preserve the second moment of the former centered initialization while
        # projecting each pathway onto its declared excitatory/inhibitory sign.
        self.w_slow = torch.rand(n_post, n_pre, generator=g) * (float(init_scale) / 2.0) * polarity
        self.w_slow.clamp_(*self._slow_weight_bounds()).mul_(self.mask)
        self.w_fast = torch.zeros(n_post, n_pre)
        # Целевая L2-норма строки для гомеостаза Тёрриджано (сохранение масштаба)
        self.target_row_norm = self.w_slow.norm(dim=1, keepdim=True).clamp(min=0.25)

        self.z_pre = torch.zeros(n_pre)     # x_j — пре-след
        self.z_post = torch.zeros(n_post)   # пост-след (для iSTDP)
        self.eligibility = torch.zeros(n_post, n_pre)  # e_ij (3-фактор)
        # Селективный холинергический тег (Genesis level2/neuron.py §2.31):
        # помечает синапсы, ко-активировавшиеся с ошибкой сильнее своего фона
        self.tag = torch.zeros(n_post, n_pre)
        self.r_err = torch.zeros(n_post)
        self.r_pre = torch.zeros(n_pre)
        self._tag_ref_ready = False

        self.theta_m = cfg.theta_m0         # метапластический порог BCM
        self.u_syn = torch.ones(n_post, n_pre)  # ресурс депрессии (SOC)
        self.stp_gain = 1.0          # изменяемое состояние астроцитарного гейта
        # Ядро внутриветочного дендритного соседства (Уровень 1: кластерная
        # гетеро-STDP). Матрица общая для всех синапсов той же ширины; в
        # экземпляре её нет, чтобы не дублировать 576 КБ и снимок состояния.
        self.spine_age = torch.zeros(n_post, n_pre)  # возраст шипиков (для прунинга)
        self.spine_health = self.mask.to(dtype=torch.float32).mul_(0.5)  # актиновый каркас H_ij
        self._hetero_ltd_last = None
        self.last_pruned: int = 0
        self.last_sprouted: int = 0
        self.total_pruned: int = 0
        self.total_sprouted: int = 0

        # --- Фаза 1 (Изъян 7 snnscience.docx) + next9.txt #2: CT-PNN + Synaptic Intelligence (arxiv 1703.04200) ---
        # Вырожденный режим по умолчанию (enable_scaffold=False): воспроизводит текущее поведение
        self.enable_scaffold: bool = False
        self.scaffold_state = torch.full((n_post, n_pre), SCAFFOLD_PLASTIC, dtype=torch.int8)
        self.replay_captures = torch.zeros((n_post, n_pre), dtype=torch.int16)
        self.pnn_maturity = torch.zeros((n_post, n_pre), dtype=torch.float32)
        self.v_max_soft: float = 0.008       # Макс. скорость изменения веса в SOFT-уровне PNN
        self.chabc_window_ticks: int = 0     # Окно лабильности после фермента ChABC
        self.sleep_cycles_survived = torch.zeros((n_post, n_pre), dtype=torch.int16)
        # Synaptic Intelligence (Zenke, Poole & Ganguli 2017, arxiv 1703.04200):
        # Онлайн-интеграл вклада синапса в снижение ошибки ω_ij = ∫ g_ij(t) dw_ij(t)
        # и нормализованная оценка важности Ω_ij = relu(ω_ij) / ((Δw_ij)^2 + ξ)
        self.si_omega = torch.zeros((n_post, n_pre), dtype=torch.float32)
        self.si_importance = torch.zeros((n_post, n_pre), dtype=torch.float32)
        self.si_w_anchor = self.w_slow.clone()
        self.si_xi: float = 1e-3
        self.last_ca_gain: float = 1.0
        self.last_shunt_gain: float = 1.0
        self.si_soft_threshold: float = 0.02
        self.si_hard_threshold: float = 0.08

        # --- Фаза 1 (Изъян 5) + next9.txt #1: SparseProp (Engelken 2023, arxiv 2312.17216) ---
        self.enable_block_sparse: bool = False
        self.block_size: int = 16
        self.crossover_density: float = 0.50
        self.gpu_arch_profile: str = "ampere"  # 'volta' (0.40) или 'ampere' (0.50) по F#66 / F#65
        self.last_block_emptiness_ratio: float = 0.0
        self.is_sleep_phase: bool = False
        self.last_flop_efficiency: float = 1.0
        self.cum_useful_macs: float = 0.0
        self.cum_issued_macs: float = 0.0
        self.sparseprop_heap: List[Tuple[float, int]] = []
        self.last_sparseprop_complexity_ops: float = 0.0
        self.last_dense_complexity_ops: float = float(n_pre * n_post)
        self.last_pdsr_open_rows: int = 0
        self.last_pdsr_all_closed_samples: int = 0
        # Opt-in PDSR counters stay on the owner device and are read only via
        # get_telemetry(), outside the tick hot path.
        self.last_useful_nnz = torch.zeros((), dtype=torch.int64, device=self.w_slow.device)
        self.cumulative_useful_nnz = torch.zeros((), dtype=torch.int64, device=self.w_slow.device)
        # --- Узкое окно пластичности (опциональный режим) ---
        # Копируется в экземпляр, чтобы режим включался на уже созданном
        # синапсе без пересборки конфига. eligibility_threshold == 0.0 — окно
        # полностью открыто, путь побитово совпадает с прежним поведением.
        self.eligibility_threshold: float = float(
            getattr(cfg, "eligibility_threshold", 0.0))
        self.hetero_ltd_suppress_inactive_pre: bool = bool(
            getattr(cfg, "hetero_ltd_suppress_inactive_pre", False))
        # Счётчик контактов, реально получивших обновление в learn() в режиме
        # окна; живёт на устройстве владельца, материализуется из телеметрии.
        self.last_updated_nnz = torch.zeros((), dtype=torch.int64, device=self.w_slow.device)
        self.cumulative_updated_nnz = torch.zeros((), dtype=torch.int64, device=self.w_slow.device)

        # --- Lab.html F#54, F#55, F#52 (accepted on P2): HetSynLayer — Гетерогенные синаптические постоянные времени ---
        # Каждый синапс (i, j) имеет собственную константу времени τ_ij, инициализированную логнормально
        # по кортикальным данным Allen Institute (с отсечением хвоста < 1.0 мс, F#54) и адаптируемую
        # к реальной временно́й статистике межспайковых интервалов входного потока (F#55)!
        self.enable_het_syn: bool = False
        # Dense HetSyn matrices are materialized only when this opt-in path is used.
        self.pre_isi_ema = torch.full((n_pre,), float(cfg.tau_x))
        self.pre_silence_ticks = torch.zeros(n_pre)

        # --- Lab.html F#58 (accepted on P7) & F#43 / F#49 (on P8): Термодинамический порог и KL-Custody ---
        self.readout_approx_noise_floor: float = 0.0

    @property
    def last_hetero_ltd(self) -> float:
        """Последняя средняя компенсаторная гетеро-LTD (ленивое чтение)."""
        value = getattr(self, "_hetero_ltd_last", None)
        return 0.0 if value is None else float(value)

    @last_hetero_ltd.setter
    def last_hetero_ltd(self, value) -> None:
        self._hetero_ltd_last = torch.as_tensor(
            value, dtype=torch.float32, device=self.w_slow.device)

    @property
    def branch_kernel(self) -> torch.Tensor:
        """Общее внутриветочное ядро для этой ширины входа (только чтение)."""
        return _branch_kernel_view(self.n_pre, self.w_slow.device)

    @branch_kernel.setter
    def branch_kernel(self, value: torch.Tensor) -> None:
        # Older runtime snapshots stored the deterministic kernel per synapse.
        # Accept that representation only when it matches the shared kernel.
        expected = _branch_kernel(self.n_pre, self.w_slow.device)
        if (not isinstance(value, torch.Tensor) or value.shape != expected.shape
                or not torch.equal(value.to(expected), expected)):
            raise ValueError("legacy branch_kernel differs from the shared kernel")

    @property
    def w(self) -> torch.Tensor:
        """Эффективный вес синапса (медленный базис + быстрый след)."""
        return (self.w_slow + self.w_fast) * self.mask

    @w.setter
    def w(self, val: torch.Tensor) -> None:
        if not bool(getattr(self, "learning_enabled", True)):
            raise RuntimeError("synaptic weight assignment is disabled in read-only mode")
        candidate = val.clamp(*self._slow_weight_bounds()) * self.mask
        mutable = self._mutable_weight_mask()
        self.w_slow.copy_(torch.where(mutable, candidate, self.w_slow))
        self.w_fast.masked_fill_(mutable, 0.0)

    @property
    def stp_gain(self) -> float:
        """Текущее скалярное состояние STP-гейта (1.0 означает без модуляции)."""
        return self._stp_gain

    def _mask_float(self) -> torch.Tensor:
        """Плотностная маска в float32 — с кэшем.

        Маска (n_post × n_pre) меняется редко, а `mask.float()` создавал
        4.19 МБ временный тензор на каждый вызов: 3840 вызовов advance_time и
        662 вызова learn на обучающую запись — это ~100 ГБ лишней работы
        аллокатора на запись (профиль 16.11: обучение 23–56 с на запись).

        Кэш живёт ВНЕ объекта (WeakKeyDictionary), а не в `vars(self)`:
        любое поле экземпляра попадает в runtime-снимок, и кэш с маской
        внутри снимка ломал сравнение состояний (тест «дерево состояний
        должно совпадать»). Кэш инвалидируется по версии маски и по её
        идентичности.
        """
        cached = _MASK_FLOAT_CACHE.get(self)
        version = int(self.mask._version)
        if cached is None or cached[2] != version or cached[0] is not self.mask:
            cached = (self.mask, self.mask.to(torch.float32), version)
            _MASK_FLOAT_CACHE[self] = cached
        return cached[1]

    @stp_gain.setter
    def stp_gain(self, value: float) -> None:
        self.set_stp_gain(value)

    def set_stp_gain(self, value: float) -> None:
        gain = float(value)
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError("stp_gain must be finite and nonnegative.")
        self._stp_gain = gain

    def _slow_weight_bounds(self) -> Tuple[float, float]:
        """Configured slow-weight range intersected with the synapse polarity."""
        low, high = float(self.cfg.w_min), float(self.cfg.w_max)
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("synaptic weight bounds must be finite and ordered")
        if self.cfg.sign == "exc":
            low, high = max(0.0, low), max(0.0, high)
        elif self.cfg.sign == "inh":
            low, high = min(0.0, low), min(0.0, high)
        else:
            raise ValueError("synapse sign must be 'exc' or 'inh'")
        if low > high:
            raise ValueError("synaptic weight range has no values with the configured sign")
        return low, high

    def _fast_weight_bounds(self) -> Tuple[float, float]:
        low, high = self._slow_weight_bounds()
        return max(low, -0.8), min(high, 0.8)

    def _protected_weight_mask(self) -> torch.Tensor:
        """Edges protected from learned-weight updates by PNN or an explicit pin."""
        protected = torch.zeros_like(self.mask)
        if bool(getattr(self, "enable_scaffold", False)):
            scaffold = getattr(self, "scaffold_state", None)
            if isinstance(scaffold, torch.Tensor) and scaffold.shape == self.mask.shape:
                protected |= scaffold == SCAFFOLD_HARD
        pinned = getattr(self, "pinned_block_mask", None)
        if isinstance(pinned, torch.Tensor) and pinned.shape == self.mask.shape:
            protected |= pinned.bool()
        return protected

    def _mutable_weight_mask(self) -> torch.Tensor:
        return self.mask & ~self._protected_weight_mask()

    def _has_weight_protection(self) -> bool:
        pinned = getattr(self, "pinned_block_mask", None)
        return bool(getattr(self, "enable_scaffold", False)) or (
            isinstance(pinned, torch.Tensor) and pinned.shape == self.mask.shape)

    def _decay_weight_reservoirs(self, dt: float, *, path: str = "clock") -> None:
        """Apply passive decay without eroding explicit pins or SOFT/HARD weights.

        Preserve the existing arithmetic/dtype of each unpinned legacy path.
        """
        if self._has_weight_protection():
            decay_mask = ~self._protected_weight_mask()
            if self.enable_scaffold:
                decay_mask &= self.scaffold_state == SCAFFOLD_PLASTIC
                if path == "legacy_active":
                    plastic = decay_mask.float()
                    self.w_fast.mul_(plastic * (0.9995 ** dt) + (1.0 - plastic))
                    self.w_slow.mul_(plastic * (self.cfg.decay ** dt) + (1.0 - plastic))
                    return
                if path == "legacy_quiet":
                    decay_mask &= self.mask
                if path == "clock":
                    self.w_fast.mul_(torch.where(decay_mask, 0.9995 ** dt, 1.0))
                    self.w_slow.mul_(torch.where(decay_mask, self.cfg.decay ** dt, 1.0))
                    return
            self.w_fast.mul_(torch.where(decay_mask, torch.full_like(self.w_fast, 0.9995 ** dt),
                                         torch.ones_like(self.w_fast)))
            self.w_slow.mul_(torch.where(decay_mask, torch.full_like(self.w_slow, self.cfg.decay ** dt),
                                         torch.ones_like(self.w_slow)))
        else:
            self.w_fast.mul_(0.9995 ** dt)
            self.w_slow.mul_(self.cfg.decay ** dt)

    # ------------------------------------------------------------------
    def set_metaplastic(self, gc: float, e2: float, h2s: float,
                        zn: float, mg: float, crh: float = 0.0,
                        theta_shift_ext: float = 0.0) -> None:
        """θ_m = θ_0 + γ_GC[GC] + γ_CRH[CRH] + γ_E2[E2] + γ_H2S[H2S] + γ_Zn[Zn] + γ_Mg[Mg]."""
        self.theta_m = (self.cfg.theta_m0 + 0.5 * gc + 0.35 * crh - 0.3 * e2
                        - 0.2 * h2s + 0.2 * zn - 0.1 * mg + theta_shift_ext)

    @torch.no_grad()
    def homeostatic_scale(self, *, sigma_factor: float = 1.0,
                          rate: float = 0.1,
                          ratio_min: float = 0.85,
                          ratio_max: float = 1.15,
                          max_step_fraction: float = 0.02,
                          weight_explode: float = 1e3,
                          weight_collapse: float = 1e-6) -> Dict[str, object]:
        """Bounded multiplicative row scaling toward the captured slow-weight norm.

        This changes only ``w_slow`` and preserves row proportions, signs, and
        the structural mask. Empty/zero rows are measured as skipped instead
        of being inflated from an invented fallback target.
        """
        # Evaluation may keep fast physiology dynamic, but homeostatic scaling
        # is a durable update to learned weights. Enforce the boundary here as
        # well as at the controller/caller.
        if not bool(getattr(self, "learning_enabled", True)):
            return {
                "status": "blocked_learning_disabled",
                "reason": "durable_weight_updates_disabled",
                "rows_total": int(self.n_post),
                "rows_eligible": 0,
                "rows_scaled": 0,
                "rows_clipped": 0,
                "rows_without_edges": int((~self.mask.any(dim=1, keepdim=True)).sum().item()),
                "rows_zero_norm": 0,
                "rows_below_collapse_threshold": 0,
                "rows_invalid_target": 0,
            }
        sigma_factor = float(sigma_factor)
        rate = float(rate)
        ratio_min, ratio_max = float(ratio_min), float(ratio_max)
        max_step_fraction = float(max_step_fraction)
        weight_explode = float(weight_explode)
        weight_collapse = float(weight_collapse)
        if not math.isfinite(sigma_factor) or sigma_factor <= 0.0:
            raise ValueError("sigma_factor must be positive and finite")
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be finite and in [0, 1]")
        if not (math.isfinite(ratio_min) and math.isfinite(ratio_max)
                and 0.0 < ratio_min <= 1.0 <= ratio_max):
            raise ValueError("ratio bounds must be finite, positive, and contain 1")
        if not math.isfinite(max_step_fraction) or not 0.0 <= max_step_fraction < 1.0:
            raise ValueError("max_step_fraction must be finite and in [0, 1)")
        if not math.isfinite(weight_explode) or weight_explode <= 0.0:
            raise ValueError("weight_explode must be positive and finite")
        if not math.isfinite(weight_collapse) or weight_collapse < 0.0:
            raise ValueError("weight_collapse must be finite and non-negative")

        norms_before = self.w_slow.norm(dim=1, keepdim=True)
        mutable_edges = self._mutable_weight_mask()
        active_rows = mutable_edges.any(dim=1, keepdim=True)
        # Pack 5 int counts and 2 float maxima into 2 D2H transfers (7->2 syncs).
        int_counts = torch.stack((
            (~torch.isfinite(self.w_slow)).sum().to(torch.int64).reshape(()),
            (~torch.isfinite(self.w_fast)).sum().to(torch.int64).reshape(()),
            (active_rows & (norms_before <= weight_collapse)).sum().to(torch.int64).reshape(()),
            (~self.mask.any(dim=1)).sum().to(torch.int64).reshape(()),
            (self.mask.any(dim=1) & ~mutable_edges.any(dim=1)).sum().to(torch.int64).reshape(()),
        )).cpu().tolist()
        max_slow_t = self.w_slow.detach().abs().amax().reshape(())
        max_fast_t = self.w_fast.detach().abs().amax().reshape(())
        max_vals = torch.stack((max_slow_t.to(torch.float64), max_fast_t.to(torch.float64))).cpu().tolist()
        nonfinite_slow = int(int_counts[0])
        nonfinite_fast = int(int_counts[1])
        max_abs_slow_raw = float(max_vals[0])
        max_abs_fast_raw = float(max_vals[1])
        max_abs_slow = max_abs_slow_raw if math.isfinite(max_abs_slow_raw) else None
        max_abs_fast = max_abs_fast_raw if math.isfinite(max_abs_fast_raw) else None
        max_abs_weight = (None if max_abs_slow is None or max_abs_fast is None
                          else max(max_abs_slow, max_abs_fast))
        nonfinite_weights = nonfinite_slow + nonfinite_fast
        weight_explosion = (nonfinite_weights > 0 or max_abs_weight is None
                            or max_abs_weight >= weight_explode)
        collapsed_rows = int(int_counts[2])
        target = getattr(self, "target_row_norm", None)
        base: Dict[str, object] = {
            "status": "not_applied",
            "rows_total": int(self.n_post),
            "rows_eligible": 0,
            "rows_scaled": 0,
            "rows_clipped": 0,
            "rows_without_edges": int(int_counts[3]),
            "rows_protected": int(int_counts[4]),
            "rows_zero_norm": 0,
            "rows_below_collapse_threshold": collapsed_rows,
            "rows_invalid_target": 0,
            "weight_collapse_threshold": weight_collapse,
            "weight_explode_threshold": weight_explode,
            "max_abs_weight_before": max_abs_weight,
            "max_abs_w_slow_before": max_abs_slow,
            "max_abs_w_fast_before": max_abs_fast,
            "nonfinite_w_slow_count": nonfinite_slow,
            "nonfinite_w_fast_count": nonfinite_fast,
            "nonfinite_weight_count": nonfinite_weights,
            "weight_explosion": bool(weight_explosion),
            "sigma_factor": sigma_factor,
            "rate": rate,
            "pre_row_norm_mean": 0.0,
            "target_row_norm_mean": 0.0,
            "post_row_norm_mean": 0.0,
            "relative_error_before": 0.0,
            "relative_error_after": 0.0,
            "applied_factor_min": 1.0,
            "applied_factor_mean": 1.0,
            "applied_factor_max": 1.0,
        }
        if not isinstance(target, torch.Tensor) or target.shape != norms_before.shape:
            base["status"] = "missing_or_invalid_target_norm"
            return base

        target = target.detach().to(device=norms_before.device, dtype=norms_before.dtype)
        has_edges = active_rows
        positive_norm = torch.isfinite(norms_before) & (norms_before > 1e-8)
        valid_target = torch.isfinite(target) & (target > 0.0)
        valid = has_edges & positive_norm & valid_target
        # Pack 3 row eligibility counts into one D2H transfer (3->1 sync).
        elig_counts = torch.stack((
            (has_edges & torch.isfinite(norms_before) & (norms_before <= 1e-8)).sum().to(torch.int64).reshape(()),
            (has_edges & ~valid_target).sum().to(torch.int64).reshape(()),
            valid.sum().to(torch.int64).reshape(()),
        )).cpu().tolist()
        base["rows_zero_norm"] = int(elig_counts[0])
        base["rows_invalid_target"] = int(elig_counts[1])
        n_valid = int(elig_counts[2])
        base["rows_eligible"] = n_valid
        if n_valid == 0:
            base["status"] = "no_valid_rows"
            return base

        norm = norms_before[valid]
        target_valid = target[valid]
        raw_ratio = target_valid / norm.clamp(min=1e-8)
        clipped_ratio = raw_ratio.clamp(min=ratio_min, max=ratio_max)
        if rate == 0.0 or max_step_fraction == 0.0:
            # A zero actuator budget is an exact no-op, even when a finite
            # sigma_factor would overflow in the tensor dtype (0 * inf).
            applied = torch.ones_like(norm)
        else:
            feedback_target = clipped_ratio * sigma_factor
            applied = (1.0 + rate * (feedback_target - 1.0)).clamp(
                min=1.0 - max_step_fraction, max=1.0 + max_step_fraction)
            if not bool(torch.isfinite(applied).all()):
                raise ValueError("nonfinite homeostatic row update")
            factors = torch.ones_like(norms_before)
            factors[valid] = applied

            scaled = self.w_slow.mul(factors).clamp(*self._slow_weight_bounds())
            self.w_slow.copy_(torch.where(mutable_edges & valid, scaled, self.w_slow) * self._mask_float())
        norms_after = self.w_slow.norm(dim=1, keepdim=True)
        post = norms_after[valid]
        rel_before = (norm - target_valid).abs() / target_valid.clamp(min=1e-8)
        rel_after = (post - target_valid).abs() / target_valid.clamp(min=1e-8)
        # Single packed D2H transfer replaces 10 separate .item() stalls.
        norm_vals = torch.stack((
            (applied.sub(1.0).abs() > 1e-8).sum().to(torch.float64).reshape(()),
            (raw_ratio != clipped_ratio).sum().to(torch.float64).reshape(()),
            norm.detach().to(torch.float64).mean().reshape(()),
            target_valid.detach().to(torch.float64).mean().reshape(()),
            post.detach().to(torch.float64).mean().reshape(()),
            rel_before.detach().to(torch.float64).mean().reshape(()),
            rel_after.detach().to(torch.float64).mean().reshape(()),
            applied.detach().to(torch.float64).min().reshape(()),
            applied.detach().to(torch.float64).mean().reshape(()),
            applied.detach().to(torch.float64).max().reshape(()),
        )).cpu().tolist()
        base.update({
            "status": "applied",
            "rows_scaled": int(norm_vals[0]),
            "rows_clipped": int(norm_vals[1]),
            "pre_row_norm_mean": float(norm_vals[2]),
            "target_row_norm_mean": float(norm_vals[3]),
            "post_row_norm_mean": float(norm_vals[4]),
            "relative_error_before": float(norm_vals[5]),
            "relative_error_after": float(norm_vals[6]),
            "applied_factor_min": float(norm_vals[7]),
            "applied_factor_mean": float(norm_vals[8]),
            "applied_factor_max": float(norm_vals[9]),
        })
        return base

    def _effective_weight(self) -> torch.Tensor:
        """Буфер эффективного веса синапса — переиспользуемый.

        `w_eff = (w_slow + w_fast) * mask * u_syn * stp_gain` раньше создавался
        заново на каждый вызов (4.19 МБ × 32 синапса × сотни тысяч вызовов за
        генерацию). Буфер живёт вне объекта, чтобы не попасть в runtime-снимок.
        Арифметика не меняется: копия w_slow, затем += w_fast, *= mask,
        *= u_syn, *= stp_gain — тот же порядок операций.
        """
        buffer = _W_EFF_CACHE.get(self)
        if (buffer is None or buffer.shape != self.w_slow.shape
                or buffer.device != self.w_slow.device
                or buffer.dtype != self.w_slow.dtype):
            buffer = torch.empty_like(self.w_slow)
            _W_EFF_CACHE[self] = buffer
        buffer.copy_(self.w_slow).add_(self.w_fast).mul_(self.mask).mul_(self.u_syn).mul_(self.stp_gain)
        return buffer

    def borrow_drive_weight(self) -> torch.Tensor:
        """Read the effective matrix immediately after drive, until its next use.

        The caller must materialize selected contacts before the synaptic
        clock advances. The reusable work buffer must never enter a frame.
        """
        if self not in _W_EFF_CACHE:
            raise RuntimeError("Missing drive-time weight buffer")
        return _W_EFF_CACHE[self].detach()

    def drive(self, x: torch.Tensor,
              apical_subspace_hint: Optional[torch.Tensor] = None,
              *, return_transmission_gate: bool = False):
        """Проводимость: g = (x @ W_eff^T), с событийным разреженным путём
        при низкой плотности активных пре-нейронов (Spiker sparse_drive)
        и опциональным алгоритмом SparseProp (next9.txt #1, arxiv 2312.17216)."""
        if self.enable_block_sparse:
            return self.drive_pdsr(
                x, apical_subspace_hint=apical_subspace_hint,
                return_transmission_gate=return_transmission_gate)
        self._validate_drive_input(x)
        x = torch.where(x.abs() > SPARSE_INPUT_THRESHOLD, x, torch.zeros_like(x))
        w_eff = self._effective_weight()
        if x.dim() == 2 and x.shape[1] >= 32:
            active_mask = (x != 0).any(dim=0)
            n_act = int(active_mask.sum().item())
            if n_act == 0:
                out = torch.zeros(x.shape[0], self.n_post,
                                  dtype=x.dtype, device=x.device)
                return (out, None) if return_transmission_gate else out
            if n_act < int(0.35 * x.shape[1]):
                idx = torch.nonzero(active_mask, as_tuple=False).flatten()
                out = x.index_select(1, idx) @ w_eff.index_select(1, idx).t()
                return (out, None) if return_transmission_gate else out
        out = x @ w_eff.t()
        return (out, None) if return_transmission_gate else out

    def _validate_drive_input(self, x: torch.Tensor) -> None:
        """Reject malformed/non-finite events before they reach a membrane."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("synaptic drive input must be a torch.Tensor")
        if x.ndim not in (1, 2) or x.shape[-1] != self.n_pre:
            raise ValueError(
                f"synaptic drive input must have shape [{self.n_pre}] or "
                f"[batch, {self.n_pre}], got {tuple(x.shape)}")
        if x.ndim == 2 and x.shape[0] == 0:
            raise ValueError("synaptic drive batch must not be empty")
        if not x.is_floating_point():
            raise TypeError("synaptic drive input must have a floating-point dtype")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("synaptic drive input must contain only finite values")

    def drive_pdsr(self, x: torch.Tensor,
                   apical_subspace_hint: Optional[torch.Tensor] = None,
                   *, return_transmission_gate: bool = False,
                   host_projection=None):
        """Propagate through active input columns and open output rows."""

        self._validate_drive_input(x)
        x2d = x.unsqueeze(0) if x.dim() == 1 else x
        x2d = torch.where(
            x2d.abs() > SPARSE_INPUT_THRESHOLD, x2d, torch.zeros_like(x2d))
        bsz = x2d.shape[0]
        b_sz = max(4, int(self.block_size))

        # 1. Активные пресинаптические нейроны (события спайков)
        pre_open_by_sample = x2d.abs() > SPARSE_INPUT_THRESHOLD
        act_pre_cols = pre_open_by_sample.any(dim=0)
        idx_pre = torch.nonzero(act_pre_cols, as_tuple=False).flatten()
        n_act_pre = idx_pre.numel()
        if n_act_pre == 0:
            self.last_flop_efficiency = 1.0
            self.last_sparseprop_complexity_ops = 1.0
            self.sparseprop_heap = []
            self.last_pdsr_open_rows = 0
            self.last_pdsr_all_closed_samples = 0
            if self.collect_telemetry:
                self.last_useful_nnz.zero_()
            out_zero = torch.zeros(bsz, self.n_post, dtype=x2d.dtype, device=x2d.device)
            result = out_zero if x.dim() == 2 else out_zero.squeeze(0)
            gate = (pre_open_by_sample, torch.zeros(
                bsz, self.n_post, dtype=torch.bool, device=x2d.device))
            return (result, gate) if return_transmission_gate else result

        # 2. Предиктивный дендритный гейт постсинаптических блоков (от апикального дендрита V_A)
        if apical_subspace_hint is not None:
            hint = apical_subspace_hint.detach().to(device=x2d.device)
            if hint.ndim == 1 and hint.shape[0] == self.n_post:
                hint = hint.unsqueeze(0).expand(bsz, -1)
            elif hint.ndim == 2 and hint.shape[1] == self.n_post:
                if hint.shape[0] == 1 and bsz > 1:
                    hint = hint.expand(bsz, -1)
                elif hint.shape[0] != bsz:
                    raise ValueError(
                        "apical_subspace_hint batch must be 1 or match the drive batch")
            else:
                raise ValueError(
                    f"apical_subspace_hint must have shape [{self.n_post}] or "
                    f"[batch, {self.n_post}], got {tuple(hint.shape)}")
            n_post_tiles = (self.n_post + b_sz - 1) // b_sz
            pad_post_hint = n_post_tiles * b_sz - self.n_post
            if pad_post_hint:
                hint = torch.cat((hint, hint.new_full((bsz, pad_post_hint), float("-inf"))), dim=1)
            tile_max = hint.view(bsz, n_post_tiles, b_sz).amax(dim=2)
            # Preserve the scalar loop's NaN behavior (NaN < -0.25 was false,
            # so that tile remained open) while reducing N tile syncs to one.
            tile_open = (tile_max >= -0.25) | torch.isnan(tile_max)
            post_open_by_sample = tile_open.repeat_interleave(b_sz, dim=1)[:, :self.n_post]
        else:
            post_open_by_sample = torch.ones(
                bsz, self.n_post, dtype=torch.bool, device=x2d.device)
        # A batch is a set of independent trajectories. The union is used only
        # to choose rows for the shared GEMM; each sample's own gate is applied
        # to its result below. An all-closed sample remains silent.
        post_open = post_open_by_sample.any(dim=0)

        n_post_blocks = (self.n_post + b_sz - 1) // b_sz
        n_pre_blocks = (self.n_pre + b_sz - 1) // b_sz
        total_blocks = max(1, n_post_blocks * n_pre_blocks)
        if self.collect_telemetry:
            # One packed D2H transfer replaces 4 separate diagnostic .item() stalls.
            pad_post = n_post_blocks * b_sz - self.n_post
            pad_pre = n_pre_blocks * b_sz - self.n_pre
            eff_mask_2d = self.mask & post_open.unsqueeze(1) & act_pre_cols.unsqueeze(0)
            if pad_post or pad_pre:
                eff_mask_2d = torch.nn.functional.pad(eff_mask_2d, (0, pad_pre, 0, pad_post))
            block_view = eff_mask_2d.view(n_post_blocks, b_sz, n_pre_blocks, b_sz)
            block_any = block_view.any(dim=3).any(dim=1)
            useful_nnz_tensor = eff_mask_2d[:self.n_post, :self.n_pre].sum()
            self.last_useful_nnz.copy_(useful_nnz_tensor)
            self.cumulative_useful_nnz.add_(useful_nnz_tensor)
            pdsr_vals = torch.stack((
                post_open.sum().to(torch.int64).reshape(()),
                (~block_any).sum().to(torch.int64).reshape(()),
                (~post_open_by_sample.any(dim=1)).sum().to(torch.int64).reshape(()),
                useful_nnz_tensor.to(torch.int64).reshape(()),
            )).cpu().tolist()
            self.last_pdsr_open_rows = int(pdsr_vals[0])
            empty_blocks = int(pdsr_vals[1])
            self.last_pdsr_all_closed_samples = int(pdsr_vals[2])
            useful_nnz = int(pdsr_vals[3])
            self.last_block_emptiness_ratio = round(empty_blocks / float(total_blocks), 4)
            hw_crossover_density = 0.40 if self.gpu_arch_profile.lower() == "volta" else 0.50
            self.crossover_density = hw_crossover_density
            mean_deg = useful_nnz / float(max(1, n_act_pre))
            log_n = math.log2(float(max(2, self.n_post)))
            self.last_sparseprop_complexity_ops = float(n_act_pre) * max(1.0, mean_deg) * log_n
            self.last_dense_complexity_ops = float(self.n_pre * self.n_post)
            effective_block_density = max(float(self.cfg.density), 0.42)
            issued_ops = max(
                1.0,
                useful_nnz / min(1.0, effective_block_density * (2.0 if not self.is_sleep_phase else 1.25)),
            )
            self.cum_useful_macs += useful_nnz
            self.cum_issued_macs += issued_ops
            self.last_flop_efficiency = min(
                1.0, self.cum_useful_macs / max(1.0, self.cum_issued_macs))
        else:
            # Отложенный счётчик открытых строк: число остаётся на устройстве,
            # контрольный путь ниже больше не зависит от хостового значения
            # (и вообще не читает его без телеметрии).
            self._pdsr_open_rows_deferred = post_open.sum()

        # 4. Project only active input columns and open output rows.
        if not self.collect_telemetry:
            # Фиксированный буфер + маска (режим без хостовых синхронизаций):
            # без чтения числа открытых строк, без nonzero/index_select по
            # строкам и без index_copy_ — закрытые строки/сэмплы гасятся
            # пост-гейтом, результат побитово совпадает с индексным путём
            # (0 * g = 0), а полностью закрытая колонка даёт те же нули.
            w_sub = self._effective_weight()
            if n_act_pre == self.n_pre:
                x_sub = x2d
            else:
                w_sub = w_sub.index_select(1, idx_pre)
                x_sub = x2d.index_select(1, idx_pre)
            if host_projection is None:
                out_sub = x_sub @ w_sub.t()
            else:
                # Only the already-gated reduction moves. All effective weights,
                # resource clocks, eligibility and learning stay on their owner.
                out_sub = host_projection(x_sub, w_sub)
            out = out_sub * post_open_by_sample.to(out_sub.dtype)
        else:
            if self.last_pdsr_open_rows == 0:
                out = x2d.new_zeros(bsz, self.n_post)
                self.sparseprop_heap = []
                result = out if x.dim() == 2 else out.squeeze(0)
                gate = (pre_open_by_sample, post_open_by_sample)
                return (result, gate) if return_transmission_gate else result
            # A silent projection needs no effective weight buffer. Full gates
            # can use the native row order without copying the matrix twice.
            w_sub = self._effective_weight()
            idx_post = None
            if self.last_pdsr_open_rows != self.n_post:
                idx_post = torch.nonzero(post_open, as_tuple=False).flatten()
                w_sub = w_sub.index_select(0, idx_post)
            if n_act_pre == self.n_pre:
                x_sub = x2d
            else:
                w_sub = w_sub.index_select(1, idx_pre)
                x_sub = x2d.index_select(1, idx_pre)
            if host_projection is None:
                out_sub = x_sub @ w_sub.t()
            else:
                # Only the already-gated reduction moves. All effective weights,
                # resource clocks, eligibility and learning stay on their owner.
                out_sub = host_projection(x_sub, w_sub)
            if idx_post is None:
                out = out_sub * post_open_by_sample.to(out_sub.dtype)
            else:
                out_sub = out_sub * post_open_by_sample.index_select(1, idx_post).to(out_sub.dtype)
                out = x2d.new_zeros(bsz, self.n_post)
                out.index_copy_(1, idx_post, out_sub)

        # 5. Optional diagnostic priority heap. It is not consumed by
        # Neuron.step() and has no scheduling effect.
        if self.collect_telemetry:
            post_drive_mag = out.abs().mean(dim=0)
            touched = torch.nonzero(post_drive_mag > 1e-7, as_tuple=False).flatten()[:64]
            magnitudes = post_drive_mag.index_select(0, touched).tolist()
            heap: List[Tuple[float, int]] = []
            for p_i, magnitude in zip(touched.tolist(), magnitudes):
                # This is an input-magnitude ordering proxy, not a predicted ISI.
                heapq.heappush(heap, (-float(magnitude), int(p_i)))
            self.sparseprop_heap = heap
        else:
            self.sparseprop_heap = []

        result = out if x.dim() == 2 else out.squeeze(0)
        gate = (pre_open_by_sample, post_open_by_sample)
        return (result, gate) if return_transmission_gate else result

    def get_telemetry(self) -> Dict[str, object]:
        """Materialize opt-in synapse telemetry outside the tick hot path."""
        if not self.collect_telemetry:
            return {"enabled": False, "name": self.name}
        dev = self.mask.device
        structural, useful, updated, cum_useful, cum_updated = (
            int(v) for v in torch.stack((
                self.mask.sum().to(device=dev, dtype=torch.int64).reshape(()),
                self.last_useful_nnz.to(device=dev, dtype=torch.int64).reshape(()),
                self.last_updated_nnz.to(device=dev, dtype=torch.int64).reshape(()),
                self.cumulative_useful_nnz.to(device=dev, dtype=torch.int64).reshape(()),
                self.cumulative_updated_nnz.to(device=dev, dtype=torch.int64).reshape(()),
            )).cpu().tolist()
        )
        return {
            "enabled": True,
            "name": self.name,
            "useful_nnz": useful,
            "cumulative_useful_nnz": cum_useful,
            "structural_synapses": structural,
            "useful_fraction": useful / max(1, structural),
            "last_pdsr_open_rows": int(self.last_pdsr_open_rows),
            "last_pdsr_all_closed_samples": int(self.last_pdsr_all_closed_samples),
            "last_block_emptiness_ratio": float(self.last_block_emptiness_ratio),
            "last_flop_efficiency": float(self.last_flop_efficiency),
            "updated_nnz": updated,
            "cumulative_updated_nnz": cum_updated,
            "updated_fraction": updated / max(1, structural),
            "eligibility_threshold": float(self.eligibility_threshold),
            "hetero_ltd_suppress_inactive_pre": bool(self.hetero_ltd_suppress_inactive_pre),
        }

    def step_het_syn_traces(self, s_pre: torch.Tensor, dt: float = 1.0, adapt_tau: bool = True) -> torch.Tensor:
        """Lab.html F#54, F#55, F#52 (accepted on P2): HetSynLayer — Гетерогенные синаптические постоянные времени.
        Обновляет матричный синаптический след с индивидуальной для каждого синапса постоянной τ_ij:
            trace[i, j] = exp(-dt / tau[i, j]) * trace[i, j] + input_spike[j]
        и при adapt_tau=True локально адаптирует распределение τ_ij под фактическую статистику
        межспайковых интервалов входного потока (F#55), предотвращая схлопывание шкал времени."""
        dt = _elapsed_time(dt)
        plan = self._prepare_het_syn_traces(s_pre, dt)
        return self._commit_het_syn_traces(plan, dt=dt, adapt_tau=adapt_tau)

    def _prepare_het_syn_traces(self, s_pre: torch.Tensor, dt: float):
        """Form the exact elapsed-time receipt before the owning clock writes.

        The optional per-contact state depends on x/tau/age/ISI and the mask,
        not on homeostatic resource or weight updates. Validate it early, then
        apply at its existing commit seam without a second device reduction.
        """
        # A trace event must be admitted before lazy allocation or elapsed
        # state writes. A 2-D singleton retains the historical mean.
        if not isinstance(s_pre, torch.Tensor) or not s_pre.is_floating_point():
            raise ValueError("HetSyn pre event must be a floating tensor")
        x = _batch_mean(s_pre.detach(), self.n_pre, name="HetSyn pre event")
        if s_pre.ndim == 1:
            x = x.clone()
        if x.device != self.w_slow.device:
            raise ValueError("HetSyn pre event device must match synapse")
        for name in ("pre_silence_ticks", "pre_isi_ema"):
            state = getattr(self, name)
            if (not state.is_floating_point() or tuple(state.shape) != (self.n_pre,)
                    or state.device != self.w_slow.device):
                raise ValueError(f"{name} must match presynaptic clock shape and device")
        if dt > torch.finfo(self.pre_silence_ticks.dtype).max:
            raise ValueError("HetSyn elapsed time exceeds trace clock range")
        fired = x > 1e-5
        for name in ("tau_syn_het", "het_trace"):
            value = getattr(self, name, None)
            if value is not None and (not value.is_floating_point()
                                      or tuple(value.shape) != (self.n_post, self.n_pre)
                                      or value.device != self.w_slow.device):
                raise ValueError(f"{name} must match synapse shape and device")
        tau_old, trace_old = getattr(self, "tau_syn_het", None), getattr(self, "het_trace", None)
        if tau_old is not None and trace_old is not None and tau_old.dtype != trace_old.dtype:
            raise ValueError("HetSyn tau and trace tensors must share dtype")
        next_age = self.pre_silence_ticks + dt
        tau_needs_validation = tau_old is not None and not self._het_tau_validated(tau_old)
        # Pack scalar validity/readiness flags in the existing single host
        # read, scanning the dense tau matrix only on unknown identity/version.
        flags = [torch.isfinite(x).all(), fired.any(),
                 (torch.isfinite(next_age) & (self.pre_silence_ticks >= 0.)).all(),
                 (torch.isfinite(self.pre_isi_ema) & (self.pre_isi_ema >= 0.)).all()]
        if tau_needs_validation:
            flags.append((torch.isfinite(tau_old) & (tau_old > 0.)).all())
        finite, any_fired, age_ok, ema_ok, *tau_ok = torch.stack(flags).cpu().tolist()
        if not finite:
            raise ValueError("HetSyn pre event must be finite")
        if not age_ok or not ema_ok:
            raise ValueError("HetSyn elapsed clock and ISI EMA must be finite and nonnegative")
        if tau_needs_validation:
            if not tau_ok[0]:
                raise ValueError("HetSyn tau must be finite and positive")
            self._mark_het_tau_validated(tau_old)
        return x, fired, next_age, any_fired

    def _commit_het_syn_traces(self, plan, *, dt: float, adapt_tau: bool) -> torch.Tensor:
        x, fired, next_age, any_fired = plan
        self._ensure_het_syn_state()
        self.pre_silence_ticks = next_age
        if any_fired:
            obs_isi = self.pre_silence_ticks[fired].clamp(min=1.0, max=5000.0)
            if adapt_tau:
                self.pre_isi_ema[fired] = 0.85 * self.pre_isi_ema[fired] + 0.15 * obs_isi
            self.pre_silence_ticks[fired] = 0.0
            if adapt_tau:
                target_col_tau = self.pre_isi_ema.unsqueeze(0)
                self.tau_syn_het = (0.96 * self.tau_syn_het + 0.04 * target_col_tau).clamp(min=1.0, max=5000.0)
                self._mark_het_tau_validated(self.tau_syn_het)

        decay_mat = self._het_decay_matrix(dt)
        self.het_trace.mul_(decay_mat).add_(x.unsqueeze(0)).mul_(self._mask_float())
        return self.het_trace

    def _het_tau_validated(self, tau):
        if tau.is_inference():
            return False
        state = _HET_VALIDATED_TAU.get(self)
        return state is not None and state[0] is tau and state[1] == int(tau._version)

    def _mark_het_tau_validated(self, tau):
        if not tau.is_inference():
            _HET_VALIDATED_TAU[self] = (tau, int(tau._version))

    def _het_decay_matrix(self, dt: float) -> torch.Tensor:
        """Матрица затухания гетеросинтического следа — с переиспользованием.

        Раньше на каждый вызов создавались пять временных матриц 1024×1024
        (decay_mat, het_trace*decay, +x, mask.float(), результат) — это
        ~21 МБ на вызов. Вызов идёт на каждом тике каждого синапса, а при
        генерации тиков сотни тысяч: аллокатор раздувал приватную память
        процесса до 16–21 ГБ (замер 16.11: «генерация жрёт 21 ГБ»).

        Теперь матрица затухания переиспользуется (буфер живёт вне объекта,
        чтобы не попасть в runtime-снимок) и пересчитывается только когда
        изменились `tau_syn_het` или шаг времени. Арифметика та же:
        ((het*decay) + x) * mask.
        """
        dt = _elapsed_time(dt)
        tau = self.tau_syn_het
        if tau.device != self.het_trace.device or tau.dtype != self.het_trace.dtype:
            raise ValueError("HetSyn tau and trace tensors must share device and dtype")
        if not self._het_tau_validated(tau):
            if not bool((torch.isfinite(tau) & (tau > 0.)).all()):
                raise ValueError("HetSyn tau must be finite and positive")
            self._mark_het_tau_validated(tau)
        if tau.is_inference():
            # Inference tensors have no version counter; never cache them.
            return torch.exp(-float(dt) / tau)
        entry = _HET_DECAY_CACHE.get(self)
        if (entry is None or entry[1] is not tau
                or entry[2] != int(tau._version) or entry[3] != float(dt)
                or entry[0].shape != self.het_trace.shape
                or entry[0].device != self.het_trace.device
                or entry[0].dtype != self.het_trace.dtype):
            buffer = (entry[0] if entry is not None
                      and entry[0].shape == self.het_trace.shape
                      and entry[0].device == self.het_trace.device
                      and entry[0].dtype == self.het_trace.dtype
                      else torch.empty_like(self.het_trace))
            torch.exp(-float(dt) / tau, out=buffer)
            _HET_DECAY_CACHE[self] = (buffer, tau, int(tau._version), float(dt))
            return buffer
        return entry[0]

    def _ensure_het_syn_state(self) -> None:
        if hasattr(self, "tau_syn_het") and hasattr(self, "het_trace"):
            return
        seed = int.from_bytes(hashlib.blake2b(self.name.encode("utf-8"), digest_size=8).digest(), "little")
        generator = torch.Generator().manual_seed(seed)
        if not hasattr(self, "tau_syn_het"):
            log_mu = math.log(max(2.0, float(self.cfg.tau_x)))
            tau = torch.exp(log_mu + 0.85 * torch.randn(
                self.n_post, self.n_pre, generator=generator))
            # Generate the deterministic initial sample on CPU as before,
            # then materialize on the actual owner device. Lazy enable after
            # moving an organism must not create incompatible CPU buffers.
            self.tau_syn_het = tau.clamp(min=1.0, max=5000.0).to(
                device=self.w_slow.device,
                dtype=(self.het_trace.dtype if hasattr(self, "het_trace") else self.w_slow.dtype))
            self._mark_het_tau_validated(self.tau_syn_het)
        if not hasattr(self, "het_trace"):
            self.het_trace = torch.zeros_like(self.tau_syn_het)

    def pin_top_block_sparse_lanes(self, keep_open_fraction: float = 0.15) -> Dict[str, float]:
        """Lab.html F#44 (ATLAS, replicated on P5): Аппаратное закрепление (Pinned Memory) блочно-разреженной маски.
        Фиксирует 85% синаптических линий с наибольшими консолидированными весами (pinned_block_mask),
        оставляя для последующей пластичности только `keep_open_fraction` (15%) открытых дорожек."""
        self.enable_scaffold = True
        if not bool(self.mask.any()):
            return {"pinned_fraction": 0.0, "top10_overlap": 0.0}
        # Masked quantiles sample the dense tensors directly, avoiding the
        # full-size gather of all active weights before the bounded sort.
        q_pin = max(0.05, min(0.95, float(keep_open_fraction)))
        thr_pin, thr_top10 = bounded_masked_quantiles(self.w_slow, self.mask, (q_pin, 0.90))
        w_abs = self.w_slow.abs()
        self.pinned_block_mask = self.mask & (w_abs >= thr_pin)
        self.scaffold_state = torch.where(
            self.pinned_block_mask,
            torch.full_like(self.scaffold_state, SCAFFOLD_HARD),
            self.scaffold_state,
        )
        top10_mask = self.mask & (w_abs >= thr_top10)
        overlap = float((self.pinned_block_mask & top10_mask).sum().item()) / float(max(1, int(top10_mask.sum().item())))
        pinned_frac = float(self.pinned_block_mask.sum().item()) / float(max(1, int(self.mask.sum().item())))
        return {
            "pinned_fraction": round(pinned_frac, 4),
            "top10_overlap": round(overlap, 4),
        }

    def capture_epoch0_snapshot(self) -> None:
        self.w_epoch0_snapshot = self.w_slow.clone()

    def kl_divergence_bits(self) -> float:
        """Lab.html F#43 (ORIN on P8): Измеряет дивергенцию Кульбака–Лейблера (в битах) между
        нормированными распределениями модулей весов эпохи 0 и текущего `w_slow` на активных связях.
        Метрика намеренно игнорирует знак, поэтому не обнаруживает sign-flip; для этого нужен отдельный
        показатель доли связей с изменившимся знаком."""
        snapshot = getattr(self, "w_epoch0_snapshot", None)
        if not isinstance(snapshot, torch.Tensor):
            raise RuntimeError("Capture the epoch-0 weight snapshot before measuring KL drift.")
        if snapshot.shape != self.w_slow.shape:
            raise RuntimeError("The epoch-0 weight snapshot shape does not match the synapse.")
        eps = 1e-6
        mask_float = self._mask_float()
        p0 = (snapshot.abs() * mask_float).flatten() + eps
        p0 = p0 / p0.sum()
        pt = (self.w_slow.abs() * mask_float).flatten() + eps
        pt = pt / pt.sum()
        kl_nats = float(torch.sum(p0 * torch.log(p0 / pt)).item())
        return round(max(0.0, kl_nats / math.log(2.0)), 5)

    def sparseprop_backward(self, post_error: torch.Tensor,
                            active_pre_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Обратное распространение ошибки/спайков по алгоритму SparseProp (arxiv 2312.17216):
        Распространяет дендритную ошибку post_error [B, N_post] обратно только через активные
        постсинаптические узлы в очереди приоритетов и их входящие CSC-списки за O(K log N)."""
        err2d = post_error.unsqueeze(0) if post_error.dim() == 1 else post_error
        bsz = err2d.shape[0]
        act_post = (err2d.abs() > 1e-6).any(dim=0)
        if not bool(act_post.any()):
            out_z = torch.zeros(bsz, self.n_pre, dtype=err2d.dtype, device=err2d.device)
            return out_z if post_error.dim() == 2 else out_z.squeeze(0)

        w_eff = self._effective_weight()
        idx_post = torch.nonzero(act_post, as_tuple=False).flatten()
        if active_pre_mask is not None and active_pre_mask.numel() == self.n_pre:
            act_pre = active_pre_mask.bool().flatten()
            if not bool(act_pre.any()):
                out_z = torch.zeros(bsz, self.n_pre, dtype=err2d.dtype, device=err2d.device)
                return out_z if post_error.dim() == 2 else out_z.squeeze(0)
            idx_pre = torch.nonzero(act_pre, as_tuple=False).flatten()
            w_sub = w_eff.index_select(0, idx_post).index_select(1, idx_pre)
            grad_sub = err2d.index_select(1, idx_post) @ w_sub
            grad_pre = torch.zeros(bsz, self.n_pre, dtype=err2d.dtype, device=err2d.device)
            grad_pre.index_copy_(1, idx_pre, grad_sub)
        else:
            w_sub = w_eff.index_select(0, idx_post)
            grad_pre = err2d.index_select(1, idx_post) @ w_sub

        return grad_pre if post_error.dim() == 2 else grad_pre.squeeze(0)

    def update_traces(self, s_pre: torch.Tensor, s_post: torch.Tensor,
                      dt: float = 1.0) -> None:
        dt = _elapsed_time(dt)
        c = self.cfg
        decay = _exp_decay(dt, c.tau_x, name="tau_x")
        x = _batch_mean(s_pre, self.n_pre, name="s_pre")
        post = _batch_mean(s_post, self.n_post, name="s_post")
        self.z_pre = self.z_pre * decay + x
        self.z_post = self.z_post * decay + post

    def advance_time(self, dt: float = 1.0,
                     s_pre: Optional[torch.Tensor] = None,
                     s_post: Optional[torch.Tensor] = None,
                     decay_weights: Optional[bool] = None,
                     plasticity_enabled: Optional[bool] = None,
                     spend_resource: Optional[bool] = None,
                     pre_active: Optional[bool] = None,
                     _legacy_spend_first: bool = False) -> None:
        """External elapsed-time update, after forward and before any teaching.

        Pre/post activity enters traces once here, even without teaching. The
        same presynaptic activity also spends short-term resource independently
        of the learning gate. Plasticity-owned
        structural traces can be frozen for speculative inference. Every
        decaying state uses its continuous-time exponential constant; no
        forward or RNG is performed.

        ``pre_active`` — готовое хостовое решение «есть ли пресинаптические
        события» для гейта расхода ресурса (max по батч-усреднённому s_pre).
        Передаётся батчем по зонам из _advance_synaptic_clock: одна общая
        редукция на такт вместо неявного float(x.max()) внутри каждого синапса.
        None — прежнее поведение с внутренней редукцией.
        """
        dt = _elapsed_time(dt)
        if dt == 0.0:
            return
        if _legacy_spend_first and (bool(getattr(self, "externally_clocked", False))
                                    or spend_resource is not True):
            raise ValueError("legacy resource schedule requires standalone presynaptic expenditure")
        c = self.cfg
        for name, event in (("s_pre", s_pre), ("s_post", s_post)):
            if event is not None:
                _require_real_payload(event, name=name)
                if event.device != self.w_slow.device:
                    raise ValueError(f"{name} event device must match synapse")
        x = torch.zeros_like(self.z_pre) if s_pre is None else s_pre.detach()
        post = torch.zeros_like(self.z_post) if s_post is None else s_post.detach()
        # The historical batched rule is a mean even for B=1: reducing -0.0
        # returns +0.0, unlike a cloned singleton row. Preserve arithmetic,
        # raw trace identity and independent storage when a 2-D input aliases
        # a trace modified below.
        x = _batch_mean(x, self.n_pre, name="s_pre")
        post = _batch_mean(post, self.n_post, name="s_post")
        # Views supplied as 1-D events can alias a trace/resource matrix
        # modified during this call. Snapshot the event before any mutation.
        # 2-D mean reductions already own storage; absent inputs are fresh.
        if s_pre is not None and s_pre.ndim == 1:
            x = x.clone()
        if s_post is not None and s_post.ndim == 1:
            post = post.clone()
        # A nonfinite event remains nonfinite after the physical batch mean;
        # also test its materialization in the receiving trace dtype. A fused
        # batch receipt catches both before changing tag, u_syn or z_pre/post.
        event_receipts = []
        if s_pre is not None:
            event_receipts.append(("s_pre", x.to(dtype=self.z_pre.dtype)))
        if s_post is not None:
            event_receipts.append(("s_post", post.to(dtype=self.z_post.dtype)))
        _require_finite_payloads(event_receipts)
        trace_decay = _exp_decay(dt, c.tau_x, name="tau_x")
        should_decay_weights = bool(getattr(self, "learning_enabled", True))
        if decay_weights is not None:
            should_decay_weights = should_decay_weights and bool(decay_weights)
        if should_decay_weights:
            decay = float(c.decay)
            if not math.isfinite(decay) or not 0.0 <= decay <= 1.0:
                raise ValueError("synaptic decay must be finite in [0, 1]")
        gln_rate = float(getattr(self, "glutamine_rate", 1.0))
        if not math.isfinite(gln_rate):
            raise ValueError("glutamine_rate must be finite")
        # Заморозка следов в read-only оценке. tag/eligibility/spine_age/
        # spine_health НЕ участвуют в прямом проходе (эффективный вес — это
        # w_slow + w_fast, маска, u_syn и stp_gain), поэтому в оценке, где
        # обучение выключено, их старение не влияет ни на ответ, ни на
        # достоверность. Замер 16.11: без этой заморозки «лёгкий» снимок не
        # мог быть лёгким — четыре буфера по 4.19 МБ на синапс менялись на
        # каждом тике и требовали клона (537 МБ на 32 синапса).
        # u_syn стареет всегда: он входит в эффективный вес и влияет на ответ.
        should_age_traces = bool(getattr(self, "learning_enabled", True))
        if plasticity_enabled is not None:
            should_age_traces = should_age_traces and bool(plasticity_enabled)
        if should_age_traces and dt > torch.finfo(self.spine_age.dtype).max:
            raise ValueError("elapsed time exceeds spine age tensor range")
        het_plan = (self._prepare_het_syn_traces(x, dt)
                    if self.enable_het_syn and should_age_traces else None)
        if should_age_traces:
            self.tag.mul_(_exp_decay(dt, 2000.0, name="tag_tau"))
            self.eligibility.mul_(_exp_decay(dt, 1000.0, name="eligibility_tau"))
        self.z_pre.mul_(trace_decay).add_(x)
        self.z_post.mul_(trace_decay).add_(post)
        ref_decay = _exp_decay(dt, 500.0, name="rate_trace_tau")
        self.r_err.mul_(ref_decay)
        self.r_pre.mul_(ref_decay)
        if should_age_traces:
            self.spine_age.add_(self._mask_float(), alpha=dt)
            self.spine_health.mul_(math.exp(dt * math.log(0.998)))
        # Frozen evaluation must not erode learned weights; traces still age.
        if should_decay_weights:
            _lsc = _lsc_before(self, "decay")
            self._decay_weight_reservoirs(dt)
            _lsc_after(_lsc, self)
        if _legacy_spend_first:
            self._legacy_resource_tick(dt, gln_rate, x)
        else:
            self._recover_resource(dt, gln_rate)
        if het_plan is not None:
            self._commit_het_syn_traces(het_plan, dt=dt,
                                        adapt_tau=bool(getattr(self, "learning_enabled", True)))
        should_spend_resource = (
            bool(getattr(self, "externally_clocked", False))
            if spend_resource is None else bool(spend_resource))
        if not _legacy_spend_first and should_spend_resource and (
                pre_active if pre_active is not None else float(x.max()) > 0.0):
            # Vesicle resources are consumed by presynaptic transmission. A
            # postsynaptic spike is not required for release, and coupling
            # depletion to post activity made the read-only path silent for
            # subthreshold events that still traverse the synapse.
            # Product owns its storage; clamp the temporary in place rather
            # than allocating another full recurrent resource matrix.
            spent = (x.unsqueeze(0) * self.mask).clamp_(0.0, 1.0)
            self.u_syn.sub_(spent, alpha=0.15).clamp_(min=0.05)
        if self.enable_scaffold and self.chabc_window_ticks > 0:
            self.chabc_window_ticks = max(0, self.chabc_window_ticks - dt)

    @torch.no_grad()
    def advance_idle(self, dt: float, *, decay_weights: Optional[bool] = None,
                     plasticity_enabled: Optional[bool] = None,
                     per_tick_ms: Optional[float] = None) -> None:
        """Advance a silent interval with the same elapsed-time rules as advance_time.

        A resource value below the floor must undergo the first tick's clamp
        before composing the remaining recovery. No presynaptic resource is spent.
        """
        dt = _elapsed_time(dt)
        if dt == 0.0:
            return
        if (bool(getattr(self, "learning_enabled", True))
                and (plasticity_enabled is None or bool(plasticity_enabled))
                and dt > torch.finfo(self.spine_age.dtype).max):
            raise ValueError("elapsed time exceeds spine age tensor range")
        if per_tick_ms is not None and (not math.isfinite(float(per_tick_ms))
                                        or float(per_tick_ms) <= 0.0):
            raise ValueError("per_tick_ms must be finite and positive")
        if per_tick_ms is not None and dt > float(per_tick_ms) and bool((self.u_syn < 0.05).any()):
            first = float(per_tick_ms)
            self.advance_time(first, decay_weights=decay_weights,
                              plasticity_enabled=plasticity_enabled, spend_resource=False)
            dt -= first
        if dt > 0.0:
            self.advance_time(dt, decay_weights=decay_weights,
                              plasticity_enabled=plasticity_enabled, spend_resource=False)

    def _cooperative_drive(self, positive):
        """Skip exactly zero bands of the stored lateral kernel on large CPUs.

        Determine support from the real kernel, including off-band contacts
        after restore. No Gaussian cutoff. Kernel version invalidates spans.
        """
        kernel = _branch_kernel(self.n_pre, self.w_slow.device)
        if (kernel.shape[1] < 256 or positive.requires_grad
                or kernel.requires_grad or kernel.is_inference()):
            return positive @ kernel
        if kernel.device.type == "cuda":
            return self._cooperative_drive_gpu(positive, kernel)
        if kernel.device.type != "cpu":
            return positive @ kernel
        cached = _BRANCH_SPANS.get(self)
        if cached is None or cached[0] is not kernel or cached[1] != kernel._version:
            spans = []
            for lo in range(0, kernel.size(1), 64):
                hi = min(kernel.size(1), lo + 64)
                used = torch.nonzero(kernel[:,lo:hi].any(dim=1)).flatten()
                if used.numel():
                    spans.append((lo, hi, int(used[0]), int(used[-1])+1))
            cached = (kernel, kernel._version, spans)
            _BRANCH_SPANS[self] = cached
        full = self.n_pre
        result = positive.new_zeros(positive.size(0), kernel.size(1))
        for lo,hi,start,end in cached[2]:
            torch.mm(positive[:,start:end], self._branch_kernel_tile(start, end, lo, hi),
                     out=result[:,lo:hi])
        if full != kernel.size(1):
            raise RuntimeError("branch kernel width drifted from the synapse input width")
        return result

    def _cooperative_drive_gpu(self, positive, kernel):
        """Multiply by a cached CSR representation of the transposed kernel.

        Opt-out via ``self.use_csr_gpu = False`` lets T4/GPU benchmarks compare
        dense GEMM directly against PyTorch beta CSR without mutating weights.
        """
        if not bool(getattr(self, "use_csr_gpu", True)):
            return positive @ kernel
        if positive.dtype not in (torch.float32, torch.float64):
            return positive @ kernel
        cached = _BRANCH_CSR_GPU.get(self)
        if cached is None or cached[0] is not kernel or cached[1] != kernel._version:
            symmetric = torch.equal(kernel, kernel.t())
            source = kernel if symmetric else kernel.t().contiguous()
            cached = (kernel, kernel._version, source.to_sparse_csr())
            _BRANCH_CSR_GPU[self] = cached
        return torch.sparse.mm(cached[2], positive.t()).t()

    def _invalidate_mask_cache(self):
        _MASK_INDICES.pop(self, None)

    def _ensure_mask_cache(self):
        mask = self.mask
        if mask.is_inference():
            return mask.nonzero(as_tuple=True)
        cached = _MASK_INDICES.get(self)
        if cached is None or cached[0] is not mask or cached[1] != mask._version:
            rows, cols = mask.nonzero(as_tuple=True)
            cached = (mask, mask._version, rows, cols)
            _MASK_INDICES[self] = cached
        return cached[2], cached[3]

    def _branch_kernel_tile(self, row_lo: int, row_hi: int,
                            col_lo: int, col_hi: int) -> torch.Tensor:
        """Срез общего ядра [row_lo:row_hi, col_lo:col_hi] без копирования на такт.

        Полная матрица остаётся неизменяемой и общей; нарезка адресуется
        базовому тензору и переиспользует его память. Раньше здесь
        индексировался `kernel` напрямую — это работало, но каждый вызов
        среза создавал новый тензор-представление, а сам кэш ядра жил в
        экземпляре на каждый синапс.
        """
        kernel = _branch_kernel(self.n_pre, self.w_slow.device)
        return kernel[row_lo:row_hi, col_lo:col_hi]

    def learn(self,
              error: torch.Tensor,      # [B,N_post] S_i - φ(V*_D) - spike_cost
              s_pre: torch.Tensor,      # [B,N_pre]
              s_post: torch.Tensor,     # [B,N_post]
              f_mod: float,             # химический гейт (скаляр)
              ltp_field: Optional[torch.Tensor] = None,
              dt: float = 1.0,
              ach: float = 0.5,
              da_phasic: Optional[float] = None,
              lambda_atp: float = 0.0,
              transmission_gate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
              ltp_field_axis: Optional[str] = None,
              ca_plateau_fraction: float = 0.0,
              ltd_shunt: float = 0.0,
              sleep_phase: bool = False) -> SynOut:
        """Трёхфакторное обновление с гетеросинаптической пластичностью (hetero-STDP),
        дофаминовым 3-м фактором на след допустимости и холинергическим тегом.
        NO coordinate fields require an explicit `ltp_field_axis` because a
        square synapse has no shape-based way to distinguish pre from post."""
        # Live credit accumulation belongs to the FP32 physical owner, not to
        # a caller's external AMP context. In particular, autocastable matrix
        # products can round or overflow before their result reaches the
        # FP32 eligibility/tag reservoir. Re-enter only for an active AMP
        # region; the ordinary FP32 path has no extra context allocation.
        device_type = self.w_slow.device.type
        if (self.w_slow.dtype == torch.float32 and device_type in ("cpu", "cuda")
                and torch.is_autocast_enabled(device_type)):
            with torch.autocast(device_type=device_type, enabled=False):
                return GenesisSynapse.learn(
                    self, error, s_pre, s_post, f_mod, ltp_field, dt, ach,
                    da_phasic, lambda_atp, transmission_gate, ltp_field_axis,
                    ca_plateau_fraction, ltd_shunt, sleep_phase)
        # Half/bfloat16 event payloads are valid inputs from external AMP.
        # Widen before batch reduction, not after losing coincidence precision.
        if self.w_slow.dtype == torch.float32:
            def master_event(value):
                return (value.float() if isinstance(value, torch.Tensor)
                        and value.dtype in (torch.float16, torch.bfloat16) else value)
            error, s_pre, s_post = map(master_event, (error, s_pre, s_post))
            f_mod, ca_plateau_fraction, ltd_shunt = map(
                master_event, (f_mod, ca_plateau_fraction, ltd_shunt))
            ltp_field = master_event(ltp_field)
        dt = _elapsed_time(dt)
        c = self.cfg
        # Дендритная химия и фаза сна входят в правило как отдельные
        # факторы, а не как замена химического гейта f_mod:
        #   * локальные Ca2+/NMDA-плато ветвей масштабируют коинциденцию
        #     (каузальный предиктор — реальный постсинаптический кальций);
        #   * шунт торможения SST гасит ассоциативную, но не гомеостатическую
        #     часть;
        #   * на SWS-такте элиджибилити не накапливается заново, поэтому
        #     ночной replay не переучивает по дневным следам.
        scalar_values = {"f_mod": f_mod, "ca_plateau_fraction": ca_plateau_fraction,
                         "ltd_shunt": ltd_shunt}
        host_values = {}
        tensor_groups = {}
        for name, value in scalar_values.items():
            if torch.is_tensor(value):
                if value.numel() != 1 or value.is_complex() or value.layout != torch.strided:
                    raise ValueError(f"{name} must be a scalar real tensor")
                tensor_groups.setdefault(value.device, []).append((name, value.detach().reshape(())))
            else:
                host_values[name] = float(value)
        # One read per device, not one synchronization per gate. Validate
        # before any durable state mutation; clipping alone cannot remove NaN.
        for group in tensor_groups.values():
            scalars = [value for _, value in group]
            # Mixed-dtype stack promotion can map a finite integer gate to
            # inf in float16 (or round its value before validation). A Python
            # float conversion corresponds to float64, so use that for mixed
            # groups while retaining one host read per device. Homogeneous
            # groups keep their original representation.
            if len({value.dtype for value in scalars}) > 1:
                scalars = [value.to(torch.float64) for value in scalars]
            values = torch.stack(scalars).cpu().tolist()
            host_values.update((name, value) for (name, _), value in zip(group, values))
        for name, value in host_values.items():
            # Keep the existing finite tensor-clamping policy: tensor gates
            # may be outside [0,1] and are clipped below. Numeric gate callers
            # retain their original explicit range check.
            if not math.isfinite(value) or (name != "f_mod" and not torch.is_tensor(scalar_values[name])
                                             and not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite" + (" and lie in [0, 1]" if name != "f_mod" else ""))
        for name, value in (("ach", ach), ("lambda_atp", lambda_atp), ("da_phasic", da_phasic)):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not math.isfinite(float(self.eligibility_threshold)) \
                or float(self.eligibility_threshold) < 0.0:
            raise ValueError("eligibility_threshold must be finite and nonnegative")
        if torch.is_tensor(ca_plateau_fraction):
            ca_gain = 0.6 + 0.8 * ca_plateau_fraction.clamp(0.0, 1.0)
        else:
            ca_gain = 0.6 + 0.8 * float(ca_plateau_fraction)
        if torch.is_tensor(ltd_shunt):
            shunt_gain = 1.0 - 0.5 * ltd_shunt.clamp(0.0, 1.0)
        else:
            shunt_gain = 1.0 - 0.5 * float(ltd_shunt)
        # Legacy teaching may be called with 1-D views of local traces.
        # Preserve these events through tag/trace/resource mutation, just as
        # advance_time does for its clock input. Ordinary batched inputs
        # remain on the existing arithmetic and allocation path.
        if isinstance(s_pre, torch.Tensor) and s_pre.ndim == 1:
            s_pre = s_pre.clone()
        if isinstance(s_post, torch.Tensor) and s_post.ndim == 1:
            s_post = s_post.clone()
        if isinstance(error, torch.Tensor) and error.ndim == 1:
            error = error.clone()
        _require_real_payload(s_pre, name="s_pre")
        x = _batch_mean(s_pre, self.n_pre, name="s_pre")
        no_field = None
        if ltp_field is not None:
            if ltp_field_axis not in ("pre", "post"):
                raise ValueError("ltp_field_axis must explicitly be 'pre' or 'post'")
            if not isinstance(ltp_field, torch.Tensor) or ltp_field.ndim != 1:
                raise ValueError("ltp_field must be a one-dimensional coordinate field")
            expected_width = self.n_pre if ltp_field_axis == "pre" else self.n_post
            if ltp_field.numel() != expected_width:
                raise ValueError(
                    f"{ltp_field_axis}-indexed ltp_field must have width {expected_width}, "
                    f"got {ltp_field.numel()}"
                )
            _require_real_payload(ltp_field, name="ltp_field")
            no_field = ltp_field.detach()
        if not bool(getattr(self, "learning_enabled", True)):
            # Preserve the read-only policy: unused error/post events are not
            # consumed, but the supplied pre event and explicit NO field must
            # still be valid before even telemetry is written.
            _require_finite_payloads([("s_pre", x)] +
                                     ([("ltp_field", no_field)] if no_field is not None else []))
            self.last_ca_gain = ca_gain
            self.last_shunt_gain = shunt_gain
            return SynOut(float(self.w_slow.abs().mean()), 0.0, torch.zeros_like(x))
        _require_real_payload(error, name="error")
        _require_real_payload(s_post, name="s_post")
        err_batch = _batch_rows(error, self.n_post, name="error")
        x_batch = _batch_rows(s_pre, self.n_pre, name="s_pre")
        post_batch = _batch_rows(s_post, self.n_post, name="s_post")
        if err_batch.shape[0] != x_batch.shape[0] or err_batch.shape[0] != post_batch.shape[0]:
            raise ValueError("error, s_pre, and s_post must have the same batch size")
        if any(value.device != self.w_slow.device for value in (err_batch, x_batch, post_batch)):
            raise ValueError("learning events must match synapse device")
        if self.w_slow.dtype == torch.float32 and any(
                value.dtype != torch.float32 for value in (err_batch, x_batch, post_batch)):
            raise ValueError("FP32 physical credit requires floating FP32 or reduced-precision events")
        # A finite Python scalar may still overflow when materialized in a
        # narrower tensor, especially before a zero coincidence is applied.
        # Reject unrepresentable scalar products before tag/eligibility writes.
        limit = torch.finfo(self.w_slow.dtype).max
        eta, ach_host = float(c.eta), float(ach)
        gain_host = float(self.stp_gain)
        ca_host = .6 + .8 * min(1., max(0., host_values["ca_plateau_fraction"]))
        shunt_host = 1. - .5 * min(1., max(0., host_values["ltd_shunt"]))
        gain_stages = (eta, host_values["f_mod"], eta * host_values["f_mod"],
                       eta * host_values["f_mod"] * ca_host * shunt_host,
                       eta * host_values["f_mod"] * ca_host * shunt_host * gain_host,
                       gain_host, ach_host, float(lambda_atp),
                       0. if da_phasic is None else float(da_phasic))
        if not all(math.isfinite(value) and abs(value) <= limit for value in gain_stages):
            raise ValueError("learning gain exceeds physical tensor range")
        err = err_batch.mean(dim=0)
        post_rate = post_batch.mean(dim=0)
        trace_decay = _exp_decay(dt, c.tau_x, name="tau_x")
        external = getattr(self, "externally_clocked", False)
        if not external and dt > torch.finfo(self.spine_age.dtype).max:
            raise ValueError("elapsed time exceeds spine age tensor range")
        if not external:
            gln_rate = float(getattr(self, "glutamine_rate", 1.0))
            if not math.isfinite(gln_rate):
                raise ValueError("glutamine_rate must be finite")
            if host_values["f_mod"] > 0.0:
                decay = float(c.decay)
                if not math.isfinite(decay) or not 0.0 <= decay <= 1.0:
                    raise ValueError("synaptic decay must be finite in [0, 1]")
        # Validate unreduced credit events as well as their actual reductions;
        # a finite row payload can still overflow a physical dtype conversion.
        event_receipts = [("error", err_batch), ("s_pre", x_batch), ("s_post", post_batch),
                          ("error mean", err), ("s_pre mean", x), ("s_post mean", post_rate)]
        if no_field is not None:
            no_field = no_field.to(device=err.device, dtype=err.dtype)
            event_receipts.append(("ltp_field", no_field))
        if transmission_gate is not None and host_values["f_mod"] > 0.0:
            pre_gate, post_gate = transmission_gate
            _require_real_payload(pre_gate, name="transmission pre gate")
            _require_real_payload(post_gate, name="transmission post gate")
            pre_gate = _batch_rows(pre_gate, self.n_pre, name="transmission pre gate")
            post_gate = _batch_rows(post_gate, self.n_post, name="transmission post gate")
            if pre_gate.shape[0] not in (1, err_batch.shape[0]) or post_gate.shape[0] not in (1, err_batch.shape[0]):
                raise ValueError("transmission gate batch must be 1 or match learning batch")
            pre_gate = pre_gate.to(device=x_batch.device,
                                   dtype=torch.promote_types(x_batch.dtype, self.z_pre.dtype))
            post_gate = post_gate.to(err_batch)
            event_receipts += [("transmission pre gate", pre_gate),
                               ("transmission post gate", post_gate)]
        _require_finite_payloads(event_receipts)
        # The standalone open gate ages HetSyn at the existing end-of-call
        # seam. Admit its independent state before any earlier weight/credit
        # mutation. A closed gate delegates admission to advance_time below.
        het_plan = (self._prepare_het_syn_traces(x, dt)
                    if not external and self.enable_het_syn and host_values["f_mod"] > 0.0
                    else None)
        # In v20 advance_time owns elapsed time, including non-teaching ticks.
        # Legacy closed teaching has no caller-owned clock; give the entire
        # elapsed interval to advance_time once. This ages eligibility and
        # optional HetSyn just as a physical tick does, without durable decay.
        if host_values["f_mod"] <= 0.0:
            if not external:
                self.advance_time(dt=dt, s_pre=s_pre, s_post=s_post,
                                  decay_weights=False, plasticity_enabled=True,
                                  spend_resource=True, _legacy_spend_first=True)
            # Rejected elapsed-time admission must not change these receipts.
            self.last_ca_gain = ca_gain
            self.last_shunt_gain = shunt_gain
            return SynOut(float(self.w_slow.abs().mean()), 0.0,
                          torch.zeros_like(x))
        self.last_ca_gain = ca_gain
        self.last_shunt_gain = shunt_gain
        if not external:
            self.tag.mul_(_exp_decay(dt, 2000.0, name="tag_tau"))
            self.spine_age.add_(self._mask_float(), alpha=dt)
            self.spine_health.mul_(math.exp(dt * math.log(0.998)))
        # Медленный пре-след + мгновенный вход дают устойчивое окно коинциденции
        x_trace_batch = 0.6 * x_batch + 0.4 * self.z_pre.unsqueeze(0)
        x_trace = x_trace_batch.mean(dim=0)
        # Signed sample means can cancel while matched within-example
        # products still carry real contact credit. A quiet batch must be
        # quiet in every sample, not just in its aggregate. Preserve the
        # exact singleton path and the existing elapsed-time owner.
        quiet_pre = x_trace if x_trace_batch.shape[0] == 1 else x_trace_batch
        quiet_error = err if err_batch.shape[0] == 1 else err_batch
        if float(quiet_pre.abs().max()) < 1e-6 and float(quiet_error.abs().max()) < 1e-6:
            if not external:
                _lsc = _lsc_before(self, "decay")
                self._decay_weight_reservoirs(dt, path="legacy_quiet")
                _lsc_after(_lsc, self)
                self._legacy_resource_tick(dt, gln_rate, x)
                self.eligibility.mul_(_exp_decay(dt, 1000.0, name="eligibility_tau"))
                self.z_pre.mul_(trace_decay).add_(x)
                self.z_post.mul_(trace_decay).add_(post_rate)
                ref_decay = _exp_decay(dt, 500.0, name="rate_trace_tau")
                self.r_err.mul_(ref_decay)
                self.r_pre.mul_(ref_decay)
                if het_plan is not None:
                    self._commit_het_syn_traces(het_plan, dt=dt, adapt_tau=True)
                if self.enable_scaffold and self.chabc_window_ticks > 0:
                    self.chabc_window_ticks = max(0, self.chabc_window_ticks - dt)
                return SynOut(float(self.w_slow.abs().mean()), 0.0, x)
            # Delayed signed DA must still reach existing eligibility in silence.

        # Селективный холинергический тег (Genesis): отклонение ко-активации от фона.
        # Матрицы строятся на месте: внешний продукт (n_post × n_pre) — это
        # 4.19 МБ на каждый вызов, а learn() зовётся сотни раз на запись.
        # `coinc` используется дальше по коду, поэтому его нельзя мутировать.
        credit_err_batch = err_batch
        credit_pre_batch = x_trace_batch
        if transmission_gate is not None:
            # Shapes were validated before the first physical/telemetry write.
            if pre_gate.shape[0] == 1 and err_batch.shape[0] > 1:
                pre_gate = pre_gate.expand(err_batch.shape[0], -1)
            if post_gate.shape[0] == 1 and err_batch.shape[0] > 1:
                post_gate = post_gate.expand(err_batch.shape[0], -1)
            pre_gate = pre_gate.to(device=x_trace_batch.device, dtype=x_trace_batch.dtype)
            post_gate = post_gate.to(device=err_batch.device, dtype=err_batch.dtype)
            credit_pre_batch = x_trace_batch * pre_gate
            credit_err_batch = err_batch * post_gate
        mask_float = self._mask_float()
        coinc = (credit_err_batch.abs().transpose(0, 1) @ credit_pre_batch)
        coinc = coinc.div_(float(err_batch.shape[0])).mul_(mask_float)
        if self._tag_ref_ready:
            ref = torch.outer(self.r_err, self.r_pre).clamp_(min=1e-4)
            surplus = torch.div(coinc, ref).sub_(1.0).clamp_(0.0, 5.0).mul_(mask_float)
            self.tag.add_(surplus, alpha=0.05 * (0.5 + ach)).clamp_(0.0, 2.0)
        alpha_ref = -math.expm1(-dt / 500.0)
        if not external:
            self.r_err.mul_(_exp_decay(dt, 500.0, name="rate_trace_tau"))
            self.r_pre.mul_(_exp_decay(dt, 500.0, name="rate_trace_tau"))
        self.r_err.add_(err.abs(), alpha=alpha_ref)
        self.r_pre.add_(x_trace, alpha=alpha_ref)
        self._tag_ref_ready = True

        # --- Уровень 2: Eligibility-trace и 3-й фактор дофамина ---
        bcm_gain_batch = torch.where(post_batch > self.theta_m, 1.0, 0.5)
        hom_coinc = ((credit_err_batch * bcm_gain_batch).transpose(0, 1) @ credit_pre_batch)
        hom_coinc = hom_coinc.div_(float(err_batch.shape[0])).mul_(mask_float)
        if not external:
            self.eligibility.mul_(_exp_decay(dt, 1000.0, name="eligibility_tau"))
        if not bool(sleep_phase):
            self.eligibility.add_(hom_coinc, alpha=0.5 + 0.5 * ach)
        else:
            # SWS: зрелые следы не усиливаются новой коинциденцией; слабые
            # источники и так отсекаются по абсолютной величине.
            self.eligibility.add_(hom_coinc, alpha=0.15 * (0.5 + 0.5 * ach))

        # External DA is a signed phasic signal, never a tonic f_mod alias.
        if external:
            da_gate = 0.0 if da_phasic is None else float(da_phasic)
        elif da_phasic is None:
            # Тензорный f_mod остаётся на устройстве (без float()).
            da_gate = f_mod if torch.is_tensor(f_mod) else float(f_mod)
        elif torch.is_tensor(f_mod):
            da_gate = (f_mod * (0.5 + max(0.0, float(da_phasic)))).clamp(min=0.05)
        else:
            da_gate = max(0.05, float(f_mod) * (0.5 + max(0.0, da_phasic)))
        dw_hom = (c.eta * f_mod * ca_gain * shunt_gain) * self.stp_gain * (
            0.65 * hom_coinc + 0.35 * da_gate * self.eligibility
        ) * mask_float

        # --- Уровень 1: Двухфазная Гетеросинаптическая STDP (Chistiakova 2014; Royer & Paré 2003) ---
        # Фаза 2 (snnscience.docx §3.9): Метаболический порог LTP от теневой цены энергии Лагранжа λ_ATP
        if lambda_atp > 0.0:
            ltp_metabolic_gate = 1.0 / (1.0 + 0.65 * max(0.0, float(lambda_atp)))
            ltp_min_thr = 0.005 * max(0.0, float(lambda_atp))
            dw_hom = torch.where(
                dw_hom > 0.0,
                torch.relu(dw_hom - ltp_min_thr) * ltp_metabolic_gate,
                dw_hom,
            )
        # 1) Внутриветочная кооперативная гетеро-LTP: соседние синапсы на дендритной ветке
        #    делят локальную Ca2+-волну и PRP-белки от потенциированных синапсов
        dw_pos = dw_hom.clamp(min=0.0)
        coop_ltp = self._cooperative_drive(dw_pos).mul_(0.12).mul_(mask_float)
        # 2) Компенсаторная гетеро-LTD (кальциневриновая волна): когда на нейроне происходит
        #    сильная гомосинаптическая LTP, НЕАКТИВНЫЕ синапсы (1 - x_j) того же нейрона
        #    испытывают пропорциональную депрессию, сохраняя общий синаптический баланс!
        row_ltp_sum = dw_pos.sum(dim=1)
        inactive_pre = 1.0 - x_trace.clamp(0.0, 1.0)
        if self.hetero_ltd_suppress_inactive_pre:
            # Режим узкого окна: компенсаторная волна не расходуется на
            # пресвязи без активности — гейт пропорционален активности x_j.
            inactive_pre = inactive_pre * x_trace.clamp(0.0, 1.0)
        if self.w_slow.device.type == "cuda":
            # Индексная сборка только для CUDA: gather по кэшу маски
            # (self._mask_i/self._mask_j) и scatter-обновление.
            i_idx, j_idx = self._ensure_mask_cache()
            hetero_vals = (0.25 * row_ltp_sum[i_idx]
                           * inactive_pre[j_idx]
                           * self.w_slow[i_idx, j_idx].clamp_min(0.0))
            # Keep the original mean over the full matrix, including absent edges.
            self._hetero_ltd_last = hetero_vals.abs().sum() / self.mask.numel()
            dw = dw_hom + coop_ltp
            dw[i_idx, j_idx] -= hetero_vals
        else:
            # Плотный векторизованный расчёт (CPU и прочие не-CUDA устройства):
            # внешнее произведение вместо gather/scatter снимает ~+6% CPU-
            # регрессию индексного пути. Порядок множителей совпадает с
            # индексной сборкой — значения побитово идентичны; множитель
            # mask_float гасит отсутствующие рёбра так же, как scatter по
            # индексам маски.
            hetero_dense = ((0.25 * row_ltp_sum).unsqueeze(1)
                            * inactive_pre.unsqueeze(0)
                            * self.w_slow.clamp_min(0.0)).mul_(mask_float)
            # Keep the original mean over the full matrix, including absent edges.
            self._hetero_ltd_last = hetero_dense.abs().sum() / self.mask.numel()
            dw = dw_hom + coop_ltp
            dw.sub_(hetero_dense)
        # Coordinate ownership is part of the signal contract, never inferred
        # from tensor length: square recurrent matrices have both dimensions
        # equal but a VolumeTransmission NO field is indexed by postsynaptic
        # calcium-emitting neurons. A deliberate presynaptic heterosynaptic
        # field remains possible only when the caller names that axis.
        if no_field is not None:
            lf = no_field.to(device=err.device, dtype=err.dtype)
            # Форма «матрица * множитель» вместо add_(..., alpha=...): alpha
            # обязан быть числом на хосте, а тензорный f_mod живёт на
            # устройстве. Для числового f_mod значения совпадают с alpha-формой.
            ltp_scale = c.eta * f_mod * 0.12
            if ltp_field_axis == "pre":
                dw.add_(torch.outer(err.abs(), lf) * self.mask * ltp_scale)
            else:
                dw.add_(torch.outer(err.abs() * lf, x_trace) * self.mask * ltp_scale)

        # --- Узкое окно пластичности (опциональный режим) ---
        # Обновляются только контакты, чей ТЕКУЩИЙ вклад в след допустимости
        # (коинциденция hom_coinc, уже включает PDSR-гейты передачи) не ниже
        # порога. Накопленный след self.eligibility растёт с τ=1000 и его
        # абсолютный порог зависел бы от длины прогона; окно по текущей
        # коинциденции самонормируется активностью и держит стабильное узкое
        # множество обновляемых контактов. Химия (ACh/NE/DA-гейты, Ca-плато,
        # шунт SST, метаболический порог λ_ATP) уже вошла в dw выше — окно
        # сужает только множество контактов, не отменяя химические факторы.
        # Порог 0.0 — окно открыто полностью: ветка не выполняется вовсе,
        # путь побитово совпадает с прежним поведением (гейт паритета).
        if self.eligibility_threshold > 0.0:
            window = (hom_coinc.abs()
                      >= float(self.eligibility_threshold)).to(dw.dtype)
            dw.mul_(window)

        # Запись: 70% в быстрый синаптический след w_fast, 30% в структурный w_slow.
        # Структурная защита от катастрофического забывания (Fusi et al. 2005):
        # зрелые консолидированные шипики с высоким здоровьем spine_health > 0.6
        # защищают свою долговременную память w_slow от разрушающей депрессии!
        shield = torch.where(dw * self.w_slow < 0,
                             (1.0 - 0.80 * self.spine_health).clamp(0.15, 1.0),
                             torch.ones_like(self.spine_health))
        dw_fast_step = dw * (0.5 + 0.5 * shield) * 0.7
        dw_slow_step = dw * shield * 0.3

        # --- Lab.html F#58 (ORIN, accepted on P7): Термодинамический порог забывания от дисперсии аппроксимации декодера ---
        if self.readout_approx_noise_floor > 0.0:
            noise_gate = (dw.abs() >= self.readout_approx_noise_floor).float()
            dw_fast_step = dw_fast_step * noise_gate
            dw_slow_step = dw_slow_step * noise_gate

        # --- Фаза 1 (Изъян 7 snnscience.docx §3.7) + next9.txt #2: CT-PNN + Synaptic Intelligence (arxiv 1703.04200) ---
        is_hard = (self._protected_weight_mask() & self.mask
                   if self._has_weight_protection() else None)
        if is_hard is not None:
            dw_fast_step = torch.where(is_hard, torch.zeros_like(dw_fast_step), dw_fast_step)
            dw_slow_step = torch.where(is_hard, torch.zeros_like(dw_slow_step), dw_slow_step)
        if self.enable_scaffold:
            if not external and self.chabc_window_ticks > 0:
                self.chabc_window_ticks = max(0, self.chabc_window_ticks - dt)
            is_soft = (self.scaffold_state == SCAFFOLD_SOFT) & (~is_hard)
            # SOFT-синапсы (незрелая PNN, Frischknecht et al. 2009) ограничивают латеральную диффузию: |Δw| <= v_max
            v_lim = (self.v_max_soft * (1.0 - 0.5 * self.pnn_maturity)).clamp(min=1e-4)
            dw_slow_step = torch.where(
                is_soft,
                torch.clamp(dw_slow_step, min=-v_lim, max=v_lim),
                dw_slow_step,
            )

        # Онлайн-оценка важности синапса Synaptic Intelligence (Zenke et al. 2017, arxiv 1703.04200):
        # Интегрируем вклад каждого синапса в снижение ошибки вдоль траектории обучения:
        #   ω_ij += (-∂L/∂w_ij) · Δw_ij(t), где локальный градиент уменьшения ошибки пропорционален hom_coinc
        # SI measures motion that survives the actual fast/slow reservoir
        # bounds. Reuse the step tensors, avoiding clones of full weight arrays.
        fast_low, fast_high = self._fast_weight_bounds()
        slow_low, slow_high = self._slow_weight_bounds()
        dw_fast_step.add_(self.w_fast).clamp_(fast_low, fast_high).sub_(self.w_fast)
        dw_slow_step.add_(self.w_slow).clamp_(slow_low, slow_high).sub_(self.w_slow)
        if is_hard is not None:
            dw_fast_step.masked_fill_(is_hard, 0.0)
            dw_slow_step.masked_fill_(is_hard, 0.0)
        step_delta_w = (dw_fast_step + dw_slow_step) * mask_float
        local_grad = hom_coinc.detach()
        si_contrib = (local_grad * step_delta_w).clamp(min=0.0)
        self.si_omega.add_(si_contrib * mask_float)
        if self.collect_telemetry:
            # Реальное число контактов, получивших ненулевое обновление веса
            # в этом вызове (в режиме узкого окна — выжившие после гейта).
            updated = ((dw_fast_step != 0) | (dw_slow_step != 0)) & self.mask
            updated_nnz = updated.sum()
            self.last_updated_nnz.copy_(updated_nnz)
            self.cumulative_updated_nnz.add_(updated_nnz)

        _lsc = _lsc_before(self, "learn", delta=dw_fast_step)
        if is_hard is None:
            self.w_fast.add_(dw_fast_step).clamp_(*self._fast_weight_bounds()).mul_(mask_float)
        else:
            self.w_fast.copy_(torch.where(is_hard, self.w_fast,
                self.w_fast.add(dw_fast_step).clamp_(*self._fast_weight_bounds()).mul_(mask_float)))
        _lsc_after(_lsc, self)
        if is_hard is None:
            self.w_slow.add_(dw_slow_step).clamp_(*self._slow_weight_bounds()).mul_(mask_float)
        else:
            self.w_slow.copy_(torch.where(is_hard, self.w_slow,
                self.w_slow.add(dw_slow_step).clamp_(*self._slow_weight_bounds()).mul_(mask_float)))
        # Актиновое здоровье шипика H_ij (Узел 4): укрепляется при ко-активации и теге,
        # медленно распадается при неиспользовании
        use_signal = coinc.add(self.tag, alpha=0.3).mul_(mask_float)
        # Passive aging already occurred exactly once in the owning clock.
        self.spine_health.add_(use_signal, alpha=0.025).clamp_(0.0, 1.0)
        # Медленная утечка к нулю (HARD и SOFT защищены от пассивного стирания!)
        if not external:
            _lsc = _lsc_before(self, "decay")
            self._decay_weight_reservoirs(dt, path="legacy_active")
            _lsc_after(_lsc, self)
        # Legacy resource evolution must not change its event order with
        # teaching activity. The external clock remains the physical owner.
        if not external:
            self._legacy_resource_tick(dt, gln_rate, x)
            if het_plan is not None:
                self._commit_het_syn_traces(het_plan, dt=dt, adapt_tau=True)
            self.z_pre.mul_(trace_decay).add_(x)
            self.z_post.mul_(trace_decay).add_(post_rate)
        return SynOut(float(self.w_slow.abs().mean()), float(dw.abs().mean()),
                      x)

    def _legacy_resource_tick(self, dt: float, gln_rate: float,
                              pre: torch.Tensor) -> None:
        """Historical standalone expenditure→recovery order for either gate."""
        if float(pre.max()) > 0.0:
            spent = (pre.unsqueeze(0) * self.mask).clamp_(0.0, 1.0)
            self.u_syn.sub_(spent, alpha=0.15).clamp_(min=0.05)
        self._recover_resource(dt, gln_rate)

    def _recover_resource(self, dt: float, gln_rate: float) -> None:
        ratio = dt * max(0.0, gln_rate) / 500.0
        if 0.0 < ratio < 1e-8:
            # Resolving e^{-r} near one is ill-conditioned for tiny r. The
            # increment u += (-expm1(-r))*(1-u) also avoids rounding 1-r to
            # one separately from the source. Keep all ordinary-step rounding
            # and the distinct legacy/external spend order unchanged.
            self.u_syn.add_((1.0 - self.u_syn) * (-math.expm1(-ratio))).clamp_(0.05, 1.0)
        else:
            recovery = 1.0 - math.exp(-ratio)
            self.u_syn.mul_(1.0 - recovery).add_(recovery).clamp_(0.05, 1.0)

    def structural_plasticity(self, prune_thresh: float = 0.015,
                              max_frac: float = 0.05,
                              error_level: Optional[float] = None,
                              microglia_boost: float = 1.0,
                              bdnf: float = 0.35,
                              allow_pruning: bool = True,
                              allow_sprouting: bool = True,
                              min_fan_in: int = 0) -> tuple[int, int]:
        """Узел 4 (Структурный Морфогенез по градиенту ошибки BDNF/NO):
        1) Прунинг слабых неиспользуемых шипиков (низкий |w|, низкий тег и низкое здоровье H_ij)
           с модуляцией внеклеточным АТФ через P2X-рецепторы микроглии (SOFT и HARD защищены PNN!);
        2) Целенаправленный спрутинг: в зонах с высокой ошибкой предсказания (error_level / r_err)
           и высоким уровнем нейротрофина BDNF плотность синапсов динамически растёт
           вдоль градиента BDNF/NO (r_err × r_pre) на свободных позициях (~mask)."""
        if not bool(getattr(self, "learning_enabled", True)):
            self.last_pruned = 0
            self.last_sprouted = 0
            return 0, 0
        # Topology deletion/rebirth is irreversible within this call. Admit
        # scalar controls and target-density parameters before the first prune.
        for name, value in (("prune_thresh", prune_thresh), ("max_frac", max_frac),
                            ("microglia_boost", microglia_boost), ("bdnf", bdnf),
                            ("error_level", error_level), ("density", self.cfg.density)):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if float(prune_thresh) < 0.0 or not 0.0 <= float(max_frac) <= 1.0:
            raise ValueError("invalid structural pruning threshold or budget")
        if not 0.0 <= float(self.cfg.density) <= 1.0:
            raise ValueError("density must lie in [0, 1]")
        if allow_sprouting:
            self._slow_weight_bounds()
        eff_prune_th = prune_thresh * max(0.5, min(2.0, float(microglia_boost)))
        w_tot = (self.w_slow + self.w_fast).abs()
        weak = (self.mask & (w_tot < eff_prune_th)
                & (self.tag < 0.05) & (self.spine_age > 20.0)
                & (self.spine_health < 0.35)) if allow_pruning else torch.zeros_like(self.mask)
        if isinstance(min_fan_in, bool) or not isinstance(min_fan_in, int) or min_fan_in < 0:
            raise ValueError("min_fan_in must be a nonnegative integer")
        if self.enable_scaffold:
            # PNN защищает SOFT и HARD синапсы от микроглиального удаления
            weak = weak & (self.scaffold_state == SCAFFOLD_PLASTIC)
        weak = weak & ~self._protected_weight_mask()
        if min_fan_in > 0 and allow_pruning:
            # Protected fan-in preservation (inspired by zano-neurodynamics):
            # cap per-row deletions so no postsynaptic neuron loses connectivity below min_fan_in.
            row_deg = self.mask.sum(dim=1, keepdim=True)
            row_budget = (row_deg - min_fan_in).clamp_min(0)
            row_rank = weak.to(torch.int64).cumsum(dim=1)
            weak = weak & (row_rank <= row_budget)
        n_weak = int(weak.sum().item())
        # A caller-specified zero budget is a real no-topology-change request;
        # don't round it up to one edge. Keep the existing address-space
        # denominator and ranking policy unchanged pending a retention target.
        max_change = max(0, int(max_frac * self.mask.numel()))
        n_prune = min(n_weak, max_change)
        if n_prune > 0:
            weak_idx = torch.nonzero(weak, as_tuple=False)[:n_prune]
            _lsc = _lsc_before(self, "topology", coords=weak_idx)
            self._reset_edge_state(weak_idx[:, 0], weak_idx[:, 1], connected=False)
            _lsc_after(_lsc, self)

        # Если в зоне высокая ошибка предсказания (r_err / error_level) или повышен BDNF,
        # нейротрофин BDNF повышает целевую плотность связей для рекрутинга новых синапсов!
        r_err_mean = float(self.r_err.mean().item())
        err_val = r_err_mean if error_level is None else max(r_err_mean, float(error_level))
        bdnf_surplus = max(0.0, float(bdnf) - 0.35)
        bdnf_density_boost = 1.0 + 0.42 * min(
            1.0, max(0.0, err_val - 0.04) * 3.2 + 0.85 * bdnf_surplus
        )
        eff_density = min(0.95, self.cfg.density * bdnf_density_boost)
        target_edges = int(round(eff_density * self.n_post * self.n_pre))
        current_edges = int(self.mask.sum().item())
        n_sprout = (min(max(n_prune, target_edges - current_edges), max_change)
                    if allow_sprouting else 0)
        if n_sprout > 0:
            empty = ~self.mask
            if bool(empty.any()):
                affinity = torch.outer(self.r_err + 1e-3, self.r_pre + 1e-3)
                scores = torch.where(empty, affinity + torch.rand_like(affinity) * 1e-3,
                                     torch.full_like(affinity, -1e9))
                flat_idx = scores.flatten().topk(min(n_sprout, int(empty.sum().item()))).indices
                rows = flat_idx // self.n_pre
                cols = flat_idx % self.n_pre
                _lsc = _lsc_before(self, "topology", coords=torch.stack((rows, cols), dim=1))
                sign = 1.0 if self.cfg.sign == "exc" else -1.0
                self._reset_edge_state(
                    rows, cols, connected=True, initial_weight=sign * 0.05)
                n_sprout = int(rows.numel())
                _lsc_after(_lsc, self)
            else:
                n_sprout = 0
        self.last_pruned = n_prune
        self.last_sprouted = n_sprout
        self.total_pruned += n_prune
        self.total_sprouted += n_sprout
        return n_prune, n_sprout

    @torch.no_grad()
    def _reset_edge_state(self, rows: torch.Tensor, cols: torch.Tensor, *,
                          connected: bool, initial_weight: float = 0.0) -> None:
        """Erase edge-local history before removal or connection rebirth."""
        rows = rows.to(device=self.mask.device, dtype=torch.long).flatten()
        cols = cols.to(device=self.mask.device, dtype=torch.long).flatten()
        if rows.numel() == 0:
            return
        if connected:
            low, high = self._slow_weight_bounds()
            weight = min(high, max(low, float(initial_weight)))
        else:
            weight = 0.0
        self.mask[rows, cols] = bool(connected)
        self._invalidate_mask_cache()
        self.w_slow[rows, cols] = weight
        self.w_fast[rows, cols] = 0.0
        self.u_syn[rows, cols] = 1.0
        self.eligibility[rows, cols] = 0.0
        self.tag[rows, cols] = 0.0
        self.spine_age[rows, cols] = 0.0
        self.spine_health[rows, cols] = 0.5 if connected else 0.0
        self.scaffold_state[rows, cols] = SCAFFOLD_PLASTIC
        self.pnn_maturity[rows, cols] = 0.0
        self.replay_captures[rows, cols] = 0
        self.sleep_cycles_survived[rows, cols] = 0
        self.si_omega[rows, cols] = 0.0
        self.si_importance[rows, cols] = 0.0
        self.si_w_anchor[rows, cols] = weight
        pinned = getattr(self, "pinned_block_mask", None)
        if isinstance(pinned, torch.Tensor) and pinned.shape == self.mask.shape:
            pinned[rows, cols] = False
        if isinstance(getattr(self, "het_trace", None), torch.Tensor):
            self.het_trace[rows, cols] = 0.0
        if isinstance(getattr(self, "tau_syn_het", None), torch.Tensor):
            self.tau_syn_het[rows, cols] = max(2.0, float(self.cfg.tau_x))

    def sprout_from_coactivity(self, pre_activity: torch.Tensor,
                               post_activity: torch.Tensor,
                               max_new_edges: int = 64,
                               target_density: Optional[float] = None) -> int:
        """Add REM associations from an old-pattern pre trace to a fresh post trace.

        Only currently absent edges with nonzero co-activity are candidates. The
        operation is deterministic and bounded by the configured density target
        and ``max_new_edges``; it never prunes or changes an existing weight.
        """
        if not bool(getattr(self, "learning_enabled", True)):
            self.last_sprouted = 0
            return 0
        pre = pre_activity.detach().float().flatten().to(self.mask.device)
        post = post_activity.detach().float().flatten().to(self.mask.device)
        if pre.numel() != self.n_pre or post.numel() != self.n_post:
            raise ValueError("co-activity traces must match synapse dimensions")
        if not bool(torch.isfinite(pre).all()) or not bool(torch.isfinite(post).all()):
            raise ValueError("co-activity traces must be finite")
        if int(max_new_edges) <= 0:
            return 0
        density = self.cfg.density if target_density is None else float(target_density)
        density = min(1.0, max(0.0, density))
        target_edges = int(round(density * self.mask.numel()))
        capacity = min(int(max_new_edges), max(0, target_edges - int(self.mask.sum().item())))
        if capacity == 0:
            self.last_sprouted = 0
            return 0

        scores = torch.outer(post.clamp(0.0, 1.0), pre.clamp(0.0, 1.0))
        candidates = (~self.mask) & (scores > 0.0)
        if self.n_post == self.n_pre:
            candidates.fill_diagonal_(False)
        n_candidates = int(candidates.sum().item())
        if n_candidates == 0:
            self.last_sprouted = 0
            return 0
        n_add = min(capacity, n_candidates)
        flat_scores = scores.flatten()
        flat_candidates = candidates.flatten()
        indices = torch.nonzero(flat_candidates, as_tuple=False).flatten()
        ranked = flat_scores.index_select(0, indices)
        # Stable tie breaking by row-major index keeps identical traces reproducible.
        order = torch.argsort(ranked, descending=True, stable=True)[:n_add]
        flat_idx = indices.index_select(0, order)
        rows = torch.div(flat_idx, self.n_pre, rounding_mode="floor")
        cols = flat_idx.remainder(self.n_pre)
        sign = 1.0 if self.cfg.sign == "exc" else -1.0
        _lsc = _lsc_before(self, "topology", coords=torch.stack((rows, cols), dim=1))
        self._reset_edge_state(
            rows, cols, connected=True, initial_weight=sign * 0.05)
        self.last_sprouted = int(n_add)
        self.total_sprouted += int(n_add)
        _lsc_after(_lsc, self)
        return int(n_add)

    def consolidate_tagged(self, replay_x: torch.Tensor, factor: float = 0.1,
                           return_stats: bool = False):
        """Conservatively capture only cue-active, tagged, connected synapses.

        Returns the number of contacts with an actual slow-weight transfer.
        Tags are consumed in proportion to the requested transfer that fit in
        slow storage; saturated slow weights retain both tag and fast remainder.
        No SHY, forward or RNG occurs.
        """
        factor = float(factor)
        if not math.isfinite(factor):
            raise ValueError("capture factor must be finite")
        if (not isinstance(replay_x, torch.Tensor) or replay_x.ndim != 1
                or replay_x.numel() != self.n_pre
                or not bool(torch.isfinite(replay_x).all())):
            raise ValueError("replay cue must be a finite vector with width n_pre")
        if not bool(getattr(self, "learning_enabled", True)):
            return ({"matching_synapses": 0, "requested_transfer_l1": 0.0,
                     "applied_transfer_l1": 0.0,
                     "status": "blocked_learning_disabled"} if return_stats else 0)
        fraction = max(0.0, min(1.0, factor))
        if fraction == 0.0:
            return ({"matching_synapses": 0, "requested_transfer_l1": 0.0,
                     "applied_transfer_l1": 0.0} if return_stats else 0)
        cue = replay_x.detach().to(self.tag.device).ne(0).unsqueeze(0)
        hit = self.tag.ne(0) & cue & self._mutable_weight_mask()
        candidate_count = int(hit.sum().item())
        if candidate_count == 0:
            return ({"matching_synapses": 0, "requested_transfer_l1": 0.0,
                     "applied_transfer_l1": 0.0} if return_stats else 0)
        slow = self.w_slow[hit]
        portion = fraction * self.w_fast[hit].clamp(*self._fast_weight_bounds())
        new_slow = (slow + portion).clamp(*self._slow_weight_bounds())
        actual_transfer = new_slow - slow
        moved = actual_transfer != 0.0
        moved_count = int(moved.sum().item())
        if moved_count:
            hit_indices = hit.nonzero(as_tuple=True)
            indices = tuple(index[moved] for index in hit_indices)
            self.w_slow[indices] = new_slow[moved]
            self.w_fast[indices] = (
                self.w_fast[indices] - actual_transfer[moved]
            ).clamp(*self._fast_weight_bounds())
            requested = portion[moved].abs()
            realized = (actual_transfer[moved].abs()
                        / requested.clamp_min(torch.finfo(requested.dtype).tiny)).clamp(0.0, 1.0)
            rounding_tolerance = (4.0 * torch.finfo(requested.dtype).eps * requested)
            realized = torch.where(
                requested - actual_transfer[moved].abs() <= rounding_tolerance,
                torch.ones_like(realized), realized)
            prior_tag = self.tag[indices].clone()
            self.tag[indices] = prior_tag * (1.0 - realized)
            if self.enable_scaffold:
                self.replay_captures[indices] = _saturating_increment_(
                    self.replay_captures[indices])
                self.pnn_maturity[indices] = (
                    self.pnn_maturity[indices] + 0.14).clamp_(0.0, 1.0)
        if return_stats:
            return {"matching_synapses": moved_count,
                    "requested_transfer_l1": float(portion.abs().sum().item()),
                    "applied_transfer_l1": float(actual_transfer.abs().sum().item())}
        return moved_count

    def consolidate(self, factor: float = 0.5,
                    spindle_gain: float = 1.0,
                    replay_x: Optional[torch.Tensor] = None,
                    return_stats: bool = False) -> Optional[Dict[str, float]]:
        """Узел 1 (Тройной осцилляторный замок сна: SO × Spindles × SWR + SHY Тонони-Чирелли)
        + Фаза 1 (Изъян 7 snnscience.docx) + next9.txt #2 (Synaptic Intelligence, arxiv 1703.04200):
        Продвижение синапса в статус SOFT и HARD определяется математическим интегралом
        его вклада в снижение ошибки Ω_ij = relu(ω_ij) / ((Δw_ij)^2 + ξ)."""
        if not bool(getattr(self, "learning_enabled", True)):
            if return_stats:
                return {"status": "blocked_learning_disabled",
                        "requested_transfer_l1": 0.0,
                        "applied_transfer_l1": 0.0,
                        "transferred_synapses": 0,
                        "connected_edges": int(self.mask.sum().item())}
            return None
        factor = float(factor)
        spindle_gain = float(spindle_gain)
        if not math.isfinite(factor) or not math.isfinite(spindle_gain):
            raise ValueError("consolidation factor and spindle gain must be finite")
        factor = min(1.0, max(0.0, factor))
        tag_boost = (1.0 + 0.6 * self.tag) * max(0.2, spindle_gain)
        replay_hit_mask = torch.zeros_like(self.mask, dtype=torch.bool)
        if replay_x is not None:
            if (not isinstance(replay_x, torch.Tensor) or replay_x.ndim != 1
                    or replay_x.numel() != self.n_pre
                    or not torch.isfinite(replay_x).all()):
                raise ValueError("replay cue must be a finite vector with width n_pre")
            rx = replay_x.detach().to(device=self.tag.device, dtype=torch.float32).clamp(0.0, 1.0)
            tag_boost = tag_boost * (0.7 + 0.6 * rx.unsqueeze(0))
            replay_hit_mask = (rx.unsqueeze(0) > 0.15) & (self.tag > 0.05) & self.mask

        slow_before = self.w_slow
        fast_before = self.w_fast.clone()
        # Protection applies to the contact state at the beginning of this
        # transaction. A SOFT contact promoted to HARD after a transfer must
        # still pay the fast-reservoir debit for that very transfer.
        protected_before = (self._protected_weight_mask() & self.mask
                            if self._has_weight_protection() else None)
        mutable = self.mask if protected_before is None else self.mask & ~protected_before
        transfer_fraction = (factor * tag_boost).clamp(0.0, 1.0)
        transfer = fast_before.clamp(*self._fast_weight_bounds()) * transfer_fraction * mutable.float()
        requested_transfer_l1 = float(transfer.abs().sum().item())

        # Обновление нормализованной оценки важности Synaptic Intelligence (Zenke et al. 2017):
        #   Δw_ij = (w_slow_new - si_w_anchor),   Ω_ij += relu(ω_ij) / ((Δw_ij)^2 + ξ)
        slow_bounds = self._slow_weight_bounds()
        w_slow_candidate = ((self.w_slow * 0.995) + transfer).clamp(*slow_bounds) * self.mask

        if self.enable_scaffold:
            # 1. Мультипликативный SHY-даунскейлинг с сохранением рангов применяется ТОЛЬКО к PLASTIC!
            is_hard = protected_before
            is_plastic = (self.scaffold_state == SCAFFOLD_PLASTIC) & mutable
            downscale = torch.where(is_plastic, torch.full_like(self.w_slow, 0.995), torch.ones_like(self.w_slow))
            eff_transfer = torch.where(mutable, transfer, torch.zeros_like(transfer))
            transfer_baseline = (slow_before * downscale).clamp(*slow_bounds) * self.mask
            self.w_slow = ((slow_before * downscale) + eff_transfer).clamp(*slow_bounds) * self.mask
            is_soft = (self.scaffold_state == SCAFFOLD_SOFT) & mutable
            if bool(is_soft.any()):
                soft_delta = (self.w_slow - transfer_baseline).clamp(
                    min=-float(self.v_max_soft), max=float(self.v_max_soft))
                self.w_slow = torch.where(
                    is_soft, (transfer_baseline + soft_delta).clamp(*slow_bounds),
                    self.w_slow) * self.mask
            self.w_slow = torch.where(is_hard, slow_before, self.w_slow) * self.mask
            delta_w_task = (self.w_slow - self.si_w_anchor) * self.mask.float()
            omega_norm = torch.relu(self.si_omega) / (delta_w_task.pow(2) + self.si_xi)
            self.si_importance = (0.85 * self.si_importance + omega_norm) * self.mask.float()

            # 2. Synaptic Intelligence + Tagging & Capture (arxiv 1703.04200 + Frey & Morris 1997):
            #    синапс переходит в SOFT и HARD не просто по совпадению SWR, а по накопленному
            #    математическому интегралу важности Синаптического Интеллекта Ω_ij!
            _saturating_increment_(self.sleep_cycles_survived, self.mask)
            si_boost = (self.si_importance / max(1e-6, self.si_hard_threshold)).clamp(0.0, 1.5)
            applied_transfer = torch.where(
                mutable, self.w_slow - transfer_baseline, torch.zeros_like(self.w_slow))
            captured = replay_hit_mask & (applied_transfer != 0.0)
            _saturating_increment_(self.replay_captures, captured)
            self.pnn_maturity = (
                self.pnn_maturity + 0.14 * captured.float() + 0.12 * si_boost
            ).clamp(0.0, 1.0)

            promote_to_soft = (
                is_plastic
                & (self.si_importance >= self.si_soft_threshold)
                & ((self.replay_captures >= 1) | (self.si_importance >= 2.0 * self.si_soft_threshold))
                & (self.w_slow.abs() >= 0.08)
                & self.mask
            )
            promote_to_hard = (
                (self.scaffold_state == SCAFFOLD_SOFT)
                & (self.si_importance >= self.si_hard_threshold)
                & (self.replay_captures >= 2)
                & (self.w_slow.abs() >= 0.14)
                & (self.pnn_maturity >= 0.35)
                & self.mask
            )
            self.scaffold_state = torch.where(
                promote_to_hard,
                torch.full_like(self.scaffold_state, SCAFFOLD_HARD),
                torch.where(
                    promote_to_soft,
                    torch.full_like(self.scaffold_state, SCAFFOLD_SOFT),
                    self.scaffold_state,
                ),
            )
            self.spine_health = torch.where(
                self.scaffold_state == SCAFFOLD_HARD,
                torch.ones_like(self.spine_health),
                self.spine_health,
            )
        else:
            # SHY (Tononi & Cirelli 2014): лёгкий глобальный даунскейлинг фоновых весов (0.5%)
            self.w_slow = w_slow_candidate
            transfer_baseline = (slow_before * 0.995).clamp(*slow_bounds) * self.mask
            if protected_before is not None:
                self.w_slow = torch.where(protected_before, slow_before, self.w_slow)
                transfer_baseline = torch.where(protected_before, slow_before, transfer_baseline)
            delta_w_task = (self.w_slow - self.si_w_anchor) * self.mask.float()
            omega_norm = torch.relu(self.si_omega) / (delta_w_task.pow(2) + self.si_xi)
            self.si_importance = (0.85 * self.si_importance + omega_norm) * self.mask.float()

        # Обновляем опорную точку якоря SI и затухаем текущий путевой интеграл ω_ij для следующей задачи/эпохи
        applied_transfer = torch.where(
            mutable, self.w_slow - transfer_baseline, torch.zeros_like(self.w_slow))
        transferred_synapses = int((applied_transfer != 0.0).sum().item())
        fast_after = (fast_before - applied_transfer).clamp(*self._fast_weight_bounds())
        if protected_before is not None:
            fast_after = torch.where(protected_before, fast_before, fast_after)
        self.w_fast.copy_(fast_after)
        self.si_w_anchor.copy_(self.w_slow)
        self.si_omega.mul_(0.25)
        self.tag.mul_(0.5)
        self.u_syn.fill_(1.0)
        if return_stats:
            return {
                "requested_transfer_l1": requested_transfer_l1,
                "applied_transfer_l1": float(applied_transfer.abs().sum().item()),
                "transferred_synapses": transferred_synapses,
                "connected_edges": int(self.mask.sum().item()),
            }
        return None

    def promote_scaffold_first(self, weight_quantile: float = 0.80) -> int:
        """Scaffold-first инициализация (snnscience.docx §3.7): опорные связи базовых паттернов
        сразу продвигаются в защищённый уровень HARD (зрелая перинейрональная сеть)."""
        self.enable_scaffold = True
        if not bool(self.mask.any()):
            return 0
        thr = bounded_masked_quantile(
            self.w_slow, self.mask, min(0.99, max(0.05, weight_quantile)))
        active_w = self.w_slow.abs()
        core_mask = self.mask & (active_w >= thr)
        self.scaffold_state = torch.where(
            core_mask,
            torch.full_like(self.scaffold_state, SCAFFOLD_HARD),
            self.scaffold_state,
        )
        self.pnn_maturity = torch.where(core_mask, torch.ones_like(self.pnn_maturity), self.pnn_maturity)
        self.spine_health = torch.where(core_mask, torch.ones_like(self.spine_health), self.spine_health)
        return int(core_mask.sum().item())

    def trigger_chabc_event(self, post_mask: Optional[torch.Tensor] = None,
                            window_ticks: int = 50) -> int:
        """Ферментативное событие Хондроитиназы ABC (ChABC, Pizzorusso et al. 2002; Gogolla et al. 2009):
        адресно растворяет зрелую перинейрональную сеть (переводит HARD -> SOFT) при подтверждённом
        сдвиге входного распределения, открывая окно повторной консолидации без стирания всей сети."""
        if post_mask is not None:
            if (not isinstance(post_mask, torch.Tensor) or post_mask.ndim != 1
                    or post_mask.numel() != self.n_post):
                raise ValueError("post_mask must be a vector with width n_post")
            post_mask = post_mask.to(device=self.scaffold_state.device, dtype=torch.bool)
        try:
            duration = int(window_ticks)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("window_ticks must be a nonnegative integer") from exc
        if duration < 0:
            raise ValueError("window_ticks must be a nonnegative integer")
        self.enable_scaffold = True
        self.chabc_window_ticks = max(self.chabc_window_ticks, duration)
        if post_mask is not None:
            target = (self.scaffold_state == SCAFFOLD_HARD) & post_mask.view(-1, 1)
        else:
            target = self.scaffold_state == SCAFFOLD_HARD
        pinned = getattr(self, "pinned_block_mask", None)
        if isinstance(pinned, torch.Tensor) and pinned.shape == self.mask.shape:
            target &= ~pinned.bool()
        n_unlocked = int(target.sum().item())
        self.scaffold_state = torch.where(
            target,
            torch.full_like(self.scaffold_state, SCAFFOLD_SOFT),
            self.scaffold_state,
        )
        self.pnn_maturity = torch.where(target, self.pnn_maturity * 0.4, self.pnn_maturity)
        return n_unlocked

    def scaffold_stats(self) -> Dict[str, float]:
        """Возвращает статистику распределения синапсов по уровням PLASTIC / SOFT / HARD и времени полужизни."""
        # Pack 4 mask/scaffold counts into 1 sync (and 2 means if non-empty: 8->2 syncs).
        scaf_counts = torch.stack((
            self.mask.sum().to(torch.int64).reshape(()),
            ((self.scaffold_state == SCAFFOLD_PLASTIC) & self.mask).sum().to(torch.int64).reshape(()),
            ((self.scaffold_state == SCAFFOLD_SOFT) & self.mask).sum().to(torch.int64).reshape(()),
            ((self.scaffold_state == SCAFFOLD_HARD) & self.mask).sum().to(torch.int64).reshape(()),
        )).cpu().tolist()
        n_mask = int(scaf_counts[0])
        total = max(1, n_mask)
        n_pl, n_sf, n_hd = int(scaf_counts[1]), int(scaf_counts[2]), int(scaf_counts[3])
        if n_mask > 0:
            mean_cycles, mean_si = torch.stack((
                self.sleep_cycles_survived[self.mask].float().mean().reshape(()),
                self.si_importance[self.mask].float().mean().reshape(()),
            )).cpu().tolist()
            mean_cycles, mean_si = float(mean_cycles), float(mean_si)
        else:
            mean_cycles, mean_si = 0.0, 0.0
        # Эффективный период полураспада памяти (half-life) растёт квадратично с числом циклов сна и долей SOFT/HARD
        protected_frac = (n_sf + 2.0 * n_hd) / max(1.0, float(total))
        est_half_life_ticks = 200.0 * (1.0 + 1.8 * mean_cycles) * (1.0 + 4.5 * protected_frac)
        return {
            "plastic_frac": n_pl / total,
            "soft_frac": n_sf / total,
            "hard_frac": n_hd / total,
            "n_hard": n_hd,
            "n_soft": n_sf,
            "mean_sleep_cycles": mean_cycles,
            "mean_si_importance": round(mean_si, 4),
            "estimated_half_life_ticks": round(est_half_life_ticks, 2),
        }

    def istdp_vogels(self, s_pre: torch.Tensor, s_post: torch.Tensor,
                     dt: float = 1.0) -> float:
        """Ингибиторный STDP Вогельса 2011 (правильная форма math.md).

        При пре-спайке: Δw=η(x_post−α), α=2ρ₀τ; при пост-спайке:
        Δw=η·x_pre. Только для sign='inh' синапсов."""
        if self.cfg.sign != "inh" or not bool(getattr(self, "learning_enabled", True)):
            return 0.0
        c = self.cfg
        x_pre = s_pre.mean(0); x_post = s_post.mean(0)
        alpha = 2.0 * c.istdp_rho0 * c.tau_x
        dw = torch.outer((x_post - alpha).clamp(min=-1.0), s_pre.mean(0)) \
            + torch.outer(s_post.mean(0), x_pre)
        mutable = self._mutable_weight_mask()
        updated = (self.w_slow - c.istdp_eta * dw * mutable.float()
                   ).clamp(*self._slow_weight_bounds())
        self.w_slow.copy_(torch.where(mutable, updated, self.w_slow))
        return float(dw.abs().mean())

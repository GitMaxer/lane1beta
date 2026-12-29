"""Гиппокампальный комплекс (§II.3.1): EC → DG → CA3 → CA1 → VTA/LC.

DG — паттерн-сепарация: экспансия + разрежение (~1-2% активных),
взрослый нейрогенез (2-3% нейронов/месяц → реинтеграция весов).
CA3 — автоассоциативная сеть Хопфилда, one-shot обучение
(η_CA3 = 10·η_cortex, ёмкость ~0.14·N).
CA1 — компаратор: mismatch ||CA3-EC_III||² → фазический DA (VTA)
и NE (LC); novelty-сигнал.
SWR-реплей: [ACh]<θ & [Adenosine]>θ → prioritized experience replay,
P(replay) ∝ |ошибка| + β·uncertainty (HOT), прокси-градиент
на кортикальные веса.
"""
from __future__ import annotations

from ziwago.research.cam_policy import current_ca3_steps

from dataclasses import dataclass
from copy import deepcopy
import math
import operator
import heapq
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch

from ..config import HippocampusCfg
from ..core.sdr import _exact_nonnegative_id


# Production passes the mean zonal extracellular adenosine here (not global
# Process S). The previous 0.55 threshold was outside the measured NREM range
# on the current v20 checkpoint (0.329–0.379), so the SWR gate could never open.
SWR_ADENOSINE_THRESHOLD = 0.35
SWR_ACH_MAX = 0.40


@dataclass
class HippoOut:
    ec: torch.Tensor
    dg: torch.Tensor
    ca3: torch.Tensor
    ca1_out: torch.Tensor
    mismatch: float
    vta_da_burst: float      # фазический DA от новизны
    lc_ne_burst: float       # фазический NE от новизны
    replayed: List[int]      # индексы реплеированных эпизодов
    adenosine: float = 0.0   # вход аденозина, реально применённый в такте
    encode_gain: float = 1.0  # ACh/аденозиновый гейт кодирования (Hasselmo 1999)
    ec_gated: Optional[torch.Tensor] = None  # EC-паттерн после гейта — то, что вошло в DG


def _validate_episode_chronology(record):
    """Caller-attested observed trajectory, not inferred from payload or slot."""
    keys = {"source_sha256", "trajectory_id", "step", "tick", "previous_tick"}
    if not isinstance(record, dict) or set(record) != keys:
        raise ValueError("Invalid episode chronology schema")
    digest, trajectory = record["source_sha256"], record["trajectory_id"]
    step, tick, prev = record["step"], record["tick"], record["previous_tick"]
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or not isinstance(trajectory, str) or not trajectory.strip()
            or type(step) is not int or step < 0 or type(tick) is not int or tick < 0
            or (step == 0 and prev is not None)
            or (step > 0 and (type(prev) is not int or not 0 <= prev < tick))):
        raise ValueError("Invalid episode chronology provenance")
    return dict(record)


def _episode_chronology(episode):
    if len(episode) <= 6:
        return None
    try:
        return _validate_episode_chronology(episode[6])
    except ValueError:
        return None


def _chronology_key(record):
    return record["source_sha256"], record["trajectory_id"], record["step"]


def _chronology_conflicts(records):
    """Find jointly impossible resident attestations without inferring events.

    Within a source/trajectory namespace, a record asserts its observed
    step/tick and (for nonzero step) its predecessor's step/tick. A feasible
    chronology has one tick per step and strictly increasing integer ticks.
    Missing steps remain unobserved, but the available tick interval must
    leave room for them. Contradictions quarantine that lineage only in the
    explicit provenance gate; the default legacy replay remains unchanged.
    """
    lineages = {}
    for record in records:
        if record is None:
            continue
        slots = lineages.setdefault(_chronology_key(record)[:2], {})
        step = record["step"]
        slots.setdefault(step, set()).add(record["tick"])
        if step:
            slots.setdefault(step - 1, set()).add(record["previous_tick"])
    conflicts = {}
    for lineage, slots in lineages.items():
        reasons = set()
        if any(len(ticks) != 1 for ticks in slots.values()):
            reasons.add("conflicting_step_tick")
        # Single-valued constraints suffice to prove these contradictions.
        # Multi-valued slots are already contradictory by themselves.
        ordered = sorted((step, next(iter(ticks))) for step, ticks in slots.items()
                         if len(ticks) == 1)
        if any(tick < step for step, tick in ordered):
            reasons.add("insufficient_origin_ticks")
        if any(t2 - t1 < s2 - s1 for (s1,t1), (s2,t2) in zip(ordered, ordered[1:])):
            reasons.add("insufficient_tick_spacing")
        if reasons:
            conflicts[lineage] = tuple(sorted(reasons))
    return conflicts


def _provenance_adjacent(a, b, step_dir, counts, conflicts=None):
    earlier, later = (a, b) if step_dir == 1 else (b, a)
    if earlier is None or later is None:
        return False
    ek, lk = _chronology_key(earlier), _chronology_key(later)
    return (counts[ek] == counts[lk] == 1 and ek[:2] == lk[:2]
            and (conflicts is None or ek[:2] not in conflicts)
            and lk[2] == ek[2]+1 and later["previous_tick"] == earlier["tick"]
            and later["tick"] > earlier["tick"])


def _swr_window(seed_idx, k, n_ep, direction, errs):
    """The native replay selection seam, free of RNG and owner mutation."""
    # Определяем направление SWR-волны:
    # 'reverse' — от финального события с высокой ошибкой/DA назад по траектории (Foster & Wilson 2006)
    # 'forward' — хронологическая консолидация последовательности (Pfeiffer & Foster 2013)
    if direction == "reverse" or (
        direction == "auto" and seed_idx >= k - 1
        and float(errs[seed_idx]) > 1.25 * float(errs.mean())
    ):
        step_dir = -1
    else:
        step_dir = 1

    if step_dir == 1:
        start_idx = min(seed_idx, max(0, n_ep - k))
        idx = [start_idx + s for s in range(k)]
    else:
        start_idx = max(seed_idx, min(n_ep - 1, k - 1))
        idx = [start_idx - s for s in range(k)]

    return step_dir, idx


def _check_swr_policy(policy, report=None):
    if policy not in ("legacy", "provenance_only") or (report is not None and not isinstance(report, dict)):
        raise ValueError("Invalid SWR transition policy or report")


def _language_token_identity(value):
    """The common native token address contract plus replay's int32 bound."""
    token = _exact_nonnegative_id(value, "language token ID")
    if token > 2**31 - 1:
        raise ValueError("language token ID exceeds the replay address bound")
    return token


def valid_language_replay_payload(payload) -> bool:
    """Whether a stored payload can supply a real query/token replay target.

    This is structural admission, not a proof of semantic correctness. Zero
    non-indexed queries remain legal legacy records; the apical code may
    still abstain. Old malformed payloads never count as usable targets.
    """
    if not isinstance(payload, dict):
        return False
    query, targets = payload.get("query"), payload.get("target_ids")
    if (not isinstance(query, torch.Tensor) or query.numel() != 64
            or query.layout != torch.strided or query.is_complex()
            or query.dtype == torch.bool or not isinstance(targets, (list, tuple))
            or not targets):
        return False
    try:
        for target in targets:
            _language_token_identity(target)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return False
    return bool(torch.isfinite(query.detach().float()).all())


def _finite_sleep_scalar(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _validate_waking_scalars(ach, adenosine, valence, salience_boost):
    for value, name in ((ach, "ACh"), (adenosine, "adenosine"),
                        (valence, "valence"), (salience_boost, "salience boost")):
        _finite_sleep_scalar(value, name)


def _validate_replay_arithmetic(populations, *, phase, squared_norm=False):
    """Reject unsafe native-dtype sums/products before sleep can mutate state.

    This is a conservative envelope for a physical replay population, not a
    rescaling of its values. A finite input alone cannot guarantee a finite
    transition outer product or sum. REM also consumes EC norms in FP32.
    Use one extrema receipt for the bank rather than a device read per row.
    """
    if not populations:
        return
    flat = torch.cat([p.reshape(-1) for p in populations])
    lo, hi = torch.aminmax(flat)
    lo, hi = torch.stack((lo, hi)).tolist()
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError(f"Invalid {phase} replay population: values must be finite")
    limit = torch.finfo(flat.dtype).max
    span = max(p.numel() for p in populations)
    # Margin protects both rounding of the native pair product and sums
    # along a batch/population axis. If computing a square norm, bound its
    # complete reduction and the explicit FP32 projection used in REM.
    if squared_norm:
        limit = min(limit, torch.finfo(torch.float32).max)
        bound = 0.5 * math.sqrt(limit / span)
    else:
        bound = min(0.5 * math.sqrt(limit), limit / (2 * span))
    if max(abs(lo), abs(hi)) > bound:
        raise ValueError(f"Invalid {phase} replay population: unsafe native arithmetic")


def _dht_episode_identity(value):
    """An address is an exact integer, never a truncated scalar or bool."""
    if (isinstance(value, bool)
            or (torch.is_tensor(value) and (value.dtype == torch.bool or value.ndim != 0))
            or getattr(getattr(value, "dtype", None), "kind", None) == "b"):
        raise ValueError("DHT episode ID must be an integer")
    try:
        return operator.index(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("DHT episode ID must be an integer") from exc


class Hippocampus:
    """Трисинаптический контур с нейрогенезом, θ-фазовым разделением и SWR-реплеем."""

    def __init__(self, cfg: HippocampusCfg, seed: int = 0):
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)
        # Единственный засеянный RNG модуля: никаких глобальных torch.randn/rand —
        # иначе инициализация и нейрогенез зависят от чужого состояния RNG.
        self._rng = g
        self.w_ec_dg = torch.randn(cfg.n_dg, cfg.n_ec, generator=g) * 0.3
        self.w_dg_ca3 = torch.randn(cfg.n_ca3, cfg.n_dg, generator=g) * 0.1
        self.w_ca3 = torch.zeros(cfg.n_ca3, cfg.n_ca3)       # автоассоциативный Хопфилд
        # Гетероассоциативная матрица cue → target (коллатерали Шаффера/CA3):
        # направленная связь «признак → партнёр», отдельно от автоассоциации.
        self.w_ca3_assoc = torch.zeros(cfg.n_ca3, cfg.n_ca3)
        self.last_ca3_metrics: Dict[str, float] = {}
        # P4 (Buzsáki 2015; Foster & Wilson 2006): асимметричная темпоральная STDP-матрица
        # в коллатералях Шаффера/CA3 для связывания эпизодов в хронологические траектории (t-1 → t)
        self.w_ca3_seq = torch.zeros(cfg.n_ca3, cfg.n_ca3)
        self._prev_ca3_act: Optional[torch.Tensor] = None
        self.w_ca3_ca1 = torch.randn(cfg.n_ec, cfg.n_ca3, generator=g) * 0.1
        # Темпороаммонический путь: прямой EC_III → CA1 (минуя DG/CA3)
        self.w_ec_ca1 = torch.randn(cfg.n_ec, cfg.n_ec, generator=g) * 0.2
        # Grid-код EC: cos(ω·proj+φ) — метрика пространства MEC
        self.grid_freq = torch.rand(cfg.n_ec, generator=g) * 4.0 + 1.0
        self.grid_phase = torch.rand(cfg.n_ec, generator=g) * 6.283
        self.w_in_ec = torch.randn(cfg.n_ec, cfg.n_ec, generator=g) * 0.5
        self.dg_age = torch.ones(cfg.n_dg)               # возраст гранул
        self.dg_thresh = torch.zeros(cfg.n_dg)           # порог возбудимости гранул
        # Реальный счётчик применений гранулы (сколько раз она вошла в DG-код).
        # Нейрогенез обязан спрашивать его, а не возраст: затирать работающую клетку нельзя.
        self.dg_usage = torch.zeros(cfg.n_dg)
        self.tick_n = 0
        self.gamma_slot_ms: float = 25.0                 # Инновация 3: 1 когнитивный шаг = 1 γ-слот (25 мс)
        self.n_stored = 0
        self.capacity = max(8, int(0.14 * cfg.n_ca3))
        # Эпизодический буфер: (ec, dg, ca3, ошибка, uncertainty[, language_payload]).
        # Старые снимки с 5-польными записями остаются валидными; языковой replay
        # хранится только у новых записей без отдельного поля объекта/миграции.
        self.episodes: List[Tuple[torch.Tensor, torch.Tensor,
                                  torch.Tensor, float, float]] = []
        self._episode_keys = set()
        self._episode_keys_owner_id = id(self.episodes)
        self.episode_epochs: List[int] = []  # число пережитых циклов сна (0 = новый эпизод, >=1 = старый)
        self.interleaved_replays: int = 0
        self.max_episodes = 512
        # Инновация 4 (Quiroga et al. 2005; Conway 2005):
        # Слой Концептуальных Клетки MTL (Concept / Grandmother Cells) и
        # Автобиографический Семантический Граф Я-Схемы (Narrative Self-Graph)
        cfg_n_conc = int(getattr(cfg, "n_concepts", 0))
        self.n_concepts = cfg_n_conc if cfg_n_conc > 0 else max(16, cfg.n_ec // 2)
        self.w_concept = torch.randn(self.n_concepts, cfg.n_ec, generator=g) * 0.35
        self.w_concept /= self.w_concept.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.w_semantic_graph = torch.zeros(self.n_concepts, self.n_concepts)
        self.w_semantic_graph_consolidated = torch.zeros(self.n_concepts, self.n_concepts)
        self.w_concept_graph = self.w_semantic_graph  # алиас нарративного графа концептов
        self.concept_salience = torch.zeros(self.n_concepts)
        self.concept_salience_floor = torch.zeros(self.n_concepts)  # метапластический щит (Fusi et al. 2005)
        self.concept_valence = torch.zeros(self.n_concepts)
        self.concept_word_anchors: Dict[int, int] = {}
        self.prev_concept_idx: int = -1
        self.last_winner_concept_idx: int = 0
        self.narrative_concept_trace = torch.zeros(self.n_concepts)
        self.last_concept_vec = torch.zeros(self.n_concepts)
        # Контекстное (медленное) состояние EC — отдельная модальность адреса эпизода,
        # а не копия мгновенного входа (см. modality_codes).
        self._context_ema = torch.zeros(cfg.n_ec)
        self.adenosine = 0.0
        self.last_encode_gain = 1.0
        self.sleep_cycles = 0
        # Фаза 2: VSA-DHT с четырьмя модальными индексами одного общего пула эпизодов.
        self.vsa_dht = SBCVSAShardedHippocampus(
            n_shards=4,
            n_blocks=16,
            block_len=64,
            shard_capacity=9600,
            seed=seed + 31,
        )

    # ------------------------------------------------------------------
    def theta_osc(self) -> float:
        """Тета-фаза ~7 Гц при одном когнитивном тике на gamma-слот (25 мс)."""
        t_bio_ms = self.tick_n * self.gamma_slot_ms
        return math.sin(2.0 * math.pi * 7.0 * t_bio_ms * 1e-3)

    def theta_gamma_osc(self) -> float:
        """Совместимый alias для фазового осциллятора на gamma-слотной базе."""
        return self.theta_osc()

    def dg_code(self, ec: torch.Tensor, *, track_usage: bool = True) -> torch.Tensor:
        """Паттерн-сепарация: разрежение до dg_sparsity (k-WTA) с учётом возраста.

        Каждое реальное применение гранулы учитывается в `dg_usage`: по этому счётчику
        (а не по возрасту) нейрогенез выбирает, какую клетку можно заменить.
        """
        drive = ec @ self.w_ec_dg.t() - self.dg_thresh.unsqueeze(0)
        k = max(1, int(self.cfg.dg_sparsity * self.cfg.n_dg))
        # Select winners by index rather than threshold comparison: ties at the
        # kth drive must not expand the active population beyond the configured
        # sparsity budget (e.g. a silent, all-zero EC input).
        winners = drive.topk(k, dim=1).indices
        act = torch.zeros_like(drive)
        act.scatter_(1, winners, 1.0)
        if track_usage:
            with torch.no_grad():
                self.dg_usage += act.detach().sum(0).to(self.dg_usage.dtype)
        return act

    def neurogenesis(self, novelty_level: float = 0.5,
                     cortisol: float = 0.2,
                     bdnf: float = 0.35) -> int:
        """Взрослый нейрогенез DG (Узел 4): скорость рождения новых гиперпластичных
        гранулярных клеток растёт от новизны/BDNF и подавляется стрессом (кортизолом).

        Новые клетки встраиваются ТОЛЬКО на место силентных гранул (dg_usage == 0), а при
        их нехватке — на место наименее используемых. Раньше строка выбиралась по возрасту
        и затиралась шумом из ГЛОБАЛЬНОГО RNG: выученные EC→DG-связи терялись, а сама
        операция зависела от чужого состояния torch.manual_seed.
        """
        novelty_level = _finite_sleep_scalar(novelty_level, "neurogenesis novelty")
        cortisol = _finite_sleep_scalar(cortisol, "neurogenesis cortisol")
        bdnf = _finite_sleep_scalar(bdnf, "neurogenesis BDNF")
        c = self.cfg
        bdnf_drive = (
            1.0
            + 1.5 * max(0.0, novelty_level)
            + 1.35 * max(0.0, bdnf - 0.45)
        )
        stress_brake = max(0.25, 1.0 - 0.6 * max(0.0, cortisol))
        frac = min(0.12, 0.022 * bdnf_drive * stress_brake)
        n_new = max(1, int(round(frac * c.n_dg)))
        self.dg_age += 1.0
        by_age = [int(i) for i in torch.argsort(self.dg_age, descending=True).tolist()]
        # Exactly the existing tensor median and per-cell values, in one
        # scalar transfer rather than synchronizing on every scanned cell.
        if self.dg_usage.numel():
            usage = torch.cat((self.dg_usage.flatten(), self.dg_usage.median().reshape(1))).tolist()
            median_usage = float(usage.pop())
        else:
            usage, median_usage = [], 0.0
        selected: List[int] = []
        for idx in by_age:                      # сначала совсем силентные
            if len(selected) >= n_new:
                break
            if float(usage[idx]) <= 0.0:
                selected.append(idx)
        for idx in by_age:                      # затем реже медианы (самые старые из них)
            if len(selected) >= n_new:
                break
            if idx not in selected and float(usage[idx]) <= median_usage:
                selected.append(idx)
        if not selected:                        # вся популяция работает — не трогаем никого
            return 0
        rows = torch.tensor(selected, dtype=torch.long)
        self.w_ec_dg[rows] = torch.randn(len(selected), c.n_ec, generator=self._rng) * 0.5
        self.dg_age[rows] = 0.0
        self.dg_usage[rows] = 0.0
        self.dg_thresh[rows] = -0.35
        self.dg_thresh = (self.dg_thresh + 0.005).clamp(max=0.0)
        return len(selected)

    def _binarize(self, pattern: torch.Tensor) -> torch.Tensor:
        """[B,N] → биполярный код ±1 по среднему (центрирование Хопфилда)."""
        p = pattern.mean(0) if pattern.dim() == 2 else pattern
        split = p.mean()
        return torch.where(p >= split, torch.ones_like(p), -torch.ones_like(p))

    @staticmethod
    def _has_informative_ca3_pattern(pattern: torch.Tensor) -> bool:
        """Whether a CA3 sample contains finite, non-constant population data.

        Mean-threshold bipolarization maps a constant vector to all +1. Such a
        baseline is not an observed engram and must not enter either the
        autoassociative or sequence writer.
        """
        if (not isinstance(pattern, torch.Tensor) or pattern.numel() < 2
                or pattern.layout != torch.strided or not pattern.is_floating_point()):
            return False
        # The writer uses the actual population dtype for batch averaging and
        # the bipolar threshold. Checking FP32-converted variation instead can
        # admit an all-positive code after BF16 rounding, or discard a real
        # nonconstant FP64 population. Require both signs of the actual code.
        p = pattern.detach()
        if p.dim() == 2:
            p = p.mean(0)
        if p.dim() != 1 or p.numel() < 2:
            return False
        split = p.mean()
        return bool(torch.isfinite(p).all() & torch.isfinite(split)
                    & (p.min() < split) & (p.max() >= split))

    def _check_ca3_write_population(self, pattern: torch.Tensor) -> None:
        # Called only for an informative sample: preserve the historical
        # abstention/reset for blank/constant physical observations.
        if pattern.shape[-1] != self.cfg.n_ca3 or pattern.device != self.w_ca3.device:
            raise ValueError("CA3 write must match the native population width/device")

    def reset_ca3_sequence(self) -> None:
        """End a sequence-learning segment so later writes cannot bridge it."""
        self._prev_ca3_act = None


    def ca3_store(self, ca3: torch.Tensor) -> None:
        """One-shot Хопфилд с биполярным центрированием по среднему (Genesis),
        гомеостазом ёмкости C=0.14N и асимметричным STDP связыванием траекторий (P4).

        Нормировка — стандартное правило Хебба: w_ij = ξ_i ξ_j / N, одиночное
        предъявление даёт аттрактор единичного масштаба (W ξ = ξ). Раньше инкремент
        домножался на 0.08 и матрица насыщалась на |w|≈0.014, поэтому в retrieval
        доминировал зажим 0.25·cue, и «pattern completion» было копированием знака
        ключа. Затухание ёмкости (P/(P+1)) оставлено — это забывание, а не масштаб.
        """
        if not self._has_informative_ca3_pattern(ca3):
            # A blank/constant physical state breaks temporal adjacency too; do
            # not let the next valid observation form a spurious long bridge.
            self.reset_ca3_sequence()
            return
        self._check_ca3_write_population(ca3)
        c = self.cfg
        xi = self._binarize(ca3)
        p = ca3.mean(0) if ca3.dim() == 2 else ca3
        dw = (torch.outer(xi, xi) / max(1, c.n_ca3))
        dw.fill_diagonal_(0.0)
        from ziwago.research.cam_ca3_dose import prepare_if_scoped
        native_decay = self.capacity / (self.capacity + 1.0) if self.n_stored >= self.capacity else 1.0
        write_decay = prepare_if_scoped(self, xi, native_decay)
        if self.n_stored >= self.capacity and write_decay != 1.0:
            self.w_ca3.mul_(write_decay)
        from ziwago.research.cam_ca3_auto_writer import auto_delta_if_scoped
        dw = auto_delta_if_scoped(self, xi, dw)
        self.w_ca3 += dw
        self.w_ca3.clamp_(-1.0, 1.0)

        # P4 (Buzsáki 2015; Foster & Wilson 2006): асимметричная STDP-пластичность
        # связывает предыдущий паттерн CA3 (t-1) с текущим (t) в направленную траекторию
        cur_act = (p >= p.mean()).float()
        if self._prev_ca3_act is not None and self._prev_ca3_act.shape == cur_act.shape:
            dw_seq = (torch.outer(cur_act, self._prev_ca3_act)
                      - 0.30 * torch.outer(self._prev_ca3_act, cur_act)) / max(1.0, float(cur_act.sum().item()))
            dw_seq.fill_diagonal_(0.0)
            self.w_ca3_seq = (0.995 * self.w_ca3_seq
                              + max(c.eta_ca3 * 12.0, 0.12) * dw_seq).clamp(-1.0, 1.0)
        self._prev_ca3_act = cur_act.detach().clone()
        self.n_stored += 1

    def ca3_store_pair(self, cue: torch.Tensor, target: torch.Tensor) -> None:
        """Гетероассоциативная запись пары cue → target (коллатерали Шаффера, CA3).

        Автоассоциативная матрица получает только ЦЕЛЬ: если записать и ключ,
        ключ станет собственным аттрактором и при извлечении вернётся сам.
        """
        if (not self._has_informative_ca3_pattern(cue)
                or not self._has_informative_ca3_pattern(target)):
            self.reset_ca3_sequence()
            return
        self._check_ca3_write_population(cue)
        self._check_ca3_write_population(target)
        if cue.device != self.w_ca3_assoc.device:
            raise ValueError("CA3 association must match the native device")
        xi_cue = self._binarize(cue)
        xi_tgt = self._binarize(target)
        dw = torch.outer(xi_tgt, xi_cue) / max(1, self.cfg.n_ca3)
        dw.fill_diagonal_(0.0)
        self.w_ca3_assoc = (self.w_ca3_assoc + dw).clamp(-1.0, 1.0)
        self.ca3_store(target)

    @staticmethod
    def _check_native_vector(value, width, reference, name, *, check_finite=True):
        # Matmul under autocast accepts compatible real floating domains; do
        # not require an exact dtype in that already-legal configuration.
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or not value.is_floating_point() or value.ndim < 1
                or value.numel() == 0 or value.shape[-1] != width
                or value.device != reference.device):
            raise ValueError(f"{name} must match the finite native population width/device")
        if value.dtype != reference.dtype:
            amp_dtypes = (torch.float16, torch.bfloat16, torch.float32)
            if (value.dtype not in amp_dtypes or reference.dtype not in amp_dtypes
                    or not torch.is_autocast_enabled(value.device.type)):
                raise ValueError(f"{name} must match the native population dtype")
        if check_finite and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")

    def ca3_predict_next(self, cue: torch.Tensor) -> torch.Tensor:
        """P4: Предсказание следующего шага эпизодической траектории через асимметричную
        матрицу переходов CA3 w_ca3_seq."""
        self._check_native_vector(cue, self.cfg.n_ca3, self.w_ca3_seq, "CA3 prediction cue")
        drive = cue @ self.w_ca3_seq.t()
        thr = drive.mean(dim=-1, keepdim=True)
        # A nonfinite recurrent drive must not masquerade as an all-zero
        # prediction merely because comparisons to NaN are false.
        if not bool(torch.isfinite(thr).all()):
            raise ValueError("Nonfinite CA3 sequence prediction drive")
        return (drive > thr).float()

    def ca3_retrieve(self, cue: torch.Tensor, cue_gain: float = 0.10) -> torch.Tensor:
        """Pattern completion: рекуррентная динамика по обученной матрице.

        a <- tanh(2·W_auto·a + 2·W_assoc·cue + 0.35·W_seq·a + cue_gain·cue)
        Внешний ключ теперь — слабое смещение (cue_gain=0.1), а не доминирующий
        член 0.25·cue: без обученной матрицы сеть ничего не достраивает.
        Метрики последнего вызова — в `ca3_metrics()`.
        """
        self._check_native_vector(cue, self.cfg.n_ca3, self.w_ca3, "CA3 retrieval cue")
        cue_gain = _finite_sleep_scalar(cue_gain, "CA3 cue gain")
        a = cue.clone()
        ach = getattr(self, "_ach", 1.0)
        theta_rec = 0.5 * (1.0 - self.theta_osc())  # сильнее на спаде теты
        # Высокий аденозин = режим recall (Hasselmo 1999): больше итераций достраивания
        ado = float(getattr(self, "adenosine", 0.0))
        n_steps = int(self.cfg.ca3_steps * (1.5 - 0.5 * ach + 0.5 * theta_rec)
                      * (1.0 + 0.5 * ado))
        assoc = cue @ self.w_ca3_assoc.t()
        nominal_steps = max(2, n_steps)
        read_steps = current_ca3_steps(self, nominal_steps)
        from ziwago.research.cam_adaptive_ca3 import adaptive_steps_if_scoped
        read_steps = adaptive_steps_if_scoped(self, cue, cue_gain, nominal_steps, read_steps)
        from ziwago.research.cam_ca3_bitguard import capture_if_scoped, correct_if_captured
        bitguard_capture = capture_if_scoped(self, cue, nominal_steps, read_steps)
        from ziwago.research.cam_native_cue_guard import continuous_capture_if_scoped, finish_cue_if_scoped
        cam_continuous_capture=continuous_capture_if_scoped(self,cue,nominal_steps,read_steps)
        for _ in range(read_steps):
            rec = a @ self.w_ca3.t()
            seq = a @ self.w_ca3_seq.t()
            a = torch.tanh(2.0 * rec + 0.35 * seq + 2.0 * assoc + cue_gain * cue)
            if bitguard_capture is not None:
                bitguard_capture.append(a.detach().clone())
            if cam_continuous_capture is not None:
                cam_continuous_capture.append(a.detach().clone())
        # Only the final recurrence drives enter last_ca3_metrics; earlier
        # scalar reductions never feed the state transition.
        if cue.device.type == "cpu":
            # CPU scalar reads do not synchronize an accelerator. Preserve the
            # cheaper scalar path, avoiding a needless packed tensor allocation.
            rec_rms = float(rec.pow(2).mean().sqrt())
            seq_rms = float(seq.pow(2).mean().sqrt())
            cue_rms = float(cue.pow(2).mean().sqrt())
            assoc_rms = float(assoc.pow(2).mean().sqrt())
        else:
            rec_rms, seq_rms, cue_rms, assoc_rms = map(float, torch.stack([
                rec.pow(2).mean().sqrt(), seq.pow(2).mean().sqrt(),
                cue.pow(2).mean().sqrt(), assoc.pow(2).mean().sqrt(),
            ]).tolist())
        # Gain sign remains in the recurrent equation. RMS is a magnitude;
        # a negative inhibitory cue cannot make attractor_share exceed one.
        cue_bias = abs(cue_gain) * cue_rms
        if not all(math.isfinite(v) for v in (rec_rms, seq_rms, cue_bias, assoc_rms)):
            raise ValueError("Nonfinite CA3 retrieval drive")
        total = rec_rms + cue_bias + assoc_rms + 0.35 * seq_rms
        self.last_ca3_metrics = {
            "recurrent_drive_rms": round(rec_rms, 6),
            "assoc_drive_rms": round(assoc_rms, 6),
            "sequence_drive_rms": round(0.35 * seq_rms, 6),
            "cue_bias_rms": round(cue_bias, 6),
            "attractor_share": round(rec_rms / total, 4) if total > 0 else 0.0,
            "n_steps": int(read_steps),
        }
        if read_steps != nominal_steps:
            self.last_ca3_metrics["cam_nominal_steps"] = int(nominal_steps)
        binary = (a > 0).float()
        native_result=correct_if_captured(self, cue, bitguard_capture, binary)
        return finish_cue_if_scoped(self,cue,cam_continuous_capture,native_result)

    def ca3_metrics(self) -> Dict[str, float]:
        """Метрики живости CA3: масштаб матрицы и вклад каналов в последнем retrieval."""
        m = dict(self.last_ca3_metrics)
        m.update({
            "stored_patterns": int(self.n_stored),
            "capacity": int(self.capacity),
            "w_rms": round(float(self.w_ca3.pow(2).mean().sqrt()), 6),
            "assoc_w_rms": round(float(self.w_ca3_assoc.pow(2).mean().sqrt()), 6),
        })
        return m

    def encode_ec(self, ec_in: torch.Tensor, ach: float = 0.8) -> torch.Tensor:
        """Детерминированное проекционное кодирование входа в пространство решётки EC."""
        rms = ec_in.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        ordinary = ec_in / rms
        finite = torch.isfinite(rms)
        # Finite large inputs can overflow x² in the ordinary FP32 RMS,
        # collapsing every coordinate to zero. Scale only the overflowing
        # rows; preserve the old computation bit-for-bit on finite RMS rows.
        # Accelerator path uses a tensor selection, not a new scalar sync.
        if ec_in.device.type == "cpu" and bool(finite.all()):
            normalized = ordinary
        else:
            scale = ec_in.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            scaled = ec_in / scale
            stable = scaled / scaled.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            normalized = torch.where(finite, ordinary, stable)
        proj = normalized @ self.w_in_ec.t()
        return torch.cos(self.grid_freq * proj + self.grid_phase)

    def concept_idx_for_ec(self, ec: torch.Tensor) -> int:
        """Возвращает индекс ведущей концептуальной клетки MTL для данного вектора EC."""
        x = ec.detach().float().mean(0) if ec.dim() == 2 else ec.detach().float().flatten()
        x_norm = x / x.norm().clamp(min=1e-6)
        sim = self.w_concept.to(x_norm.device) @ x_norm
        return int(sim.argmax().item())

    def _strengthen_semantic_bridges(
        self,
        source_idx: int,
        trace: torch.Tensor,
        *,
        threshold: float,
        gain: float,
        reverse_gain: float,
        salience: float,
    ) -> None:
        """Vectorized update of directed semantic bridges from an active trace."""
        trace_cpu = trace.detach().to(
            device=self.w_semantic_graph.device,
            dtype=self.w_semantic_graph.dtype,
        ).flatten()[:self.n_concepts]
        active = trace_cpu > float(threshold)
        active[source_idx] = False
        if not bool(active.any()):
            return
        increments = trace_cpu * (float(gain) * min(2.0, float(salience)))
        row = self.w_semantic_graph[source_idx]
        col = self.w_semantic_graph[:, source_idx]
        row[active] = torch.clamp(row[active] + increments[active], max=2.0)
        col[active] = torch.clamp(
            col[active] + float(reverse_gain) * increments[active], max=2.0
        )

    def anchor_or_update_word_concept(
        self,
        word_id: int,
        ec_word: torch.Tensor,
        salience: float = 0.65,
        valence: float = 0.0,
        learn: bool = True,
        pre_clause_trace: Optional[torch.Tensor] = None,
    ) -> int:
        """Закрепляет или обновляет специализированную концептуальную клетку MTL
        для содержательного слова word_id с защитой метапластическим щитом."""
        # Anchoring is a writer: reject invalid inputs before registering a
        # word owner, changing a prototype or touching the semantic graph.
        if (type(word_id) is not int or word_id < 0
                or not isinstance(learn, bool)
                or not isinstance(ec_word, torch.Tensor)
                or ec_word.layout != torch.strided or not ec_word.is_floating_point()
                or ec_word.ndim not in (1, 2) or ec_word.numel() == 0
                or ec_word.shape[-1] != self.cfg.n_ec):
            raise ValueError("Invalid word concept anchor or EC population")
        salience = _finite_sleep_scalar(salience, "concept salience")
        valence = _finite_sleep_scalar(valence, "concept valence")
        limit = torch.finfo(self.concept_valence.dtype).max
        if abs(valence) > limit or abs(salience) > limit:
            raise ValueError("Concept modulators are outside the storage range")
        if pre_clause_trace is not None:
            if (not isinstance(pre_clause_trace, torch.Tensor)
                    or pre_clause_trace.layout != torch.strided
                    or pre_clause_trace.dtype != self.narrative_concept_trace.dtype
                    or pre_clause_trace.shape != (self.n_concepts,)
                    or not bool(torch.isfinite(pre_clause_trace).all())):
                raise ValueError("Pre-clause trace must be one finite concept vector")
        x = ec_word.detach().float().mean(0) if ec_word.dim() == 2 else ec_word.detach().float().flatten()
        if not bool(torch.isfinite(x).all()):
            raise ValueError("Word concept input must be finite after FP32 conversion")
        x_norm = x / x.norm().clamp(min=1e-6)
        if word_id in self.concept_word_anchors:
            win_idx = self.concept_word_anchors[word_id]
        else:
            sim = self.w_concept.to(x_norm.device) @ x_norm
            used = set(self.concept_word_anchors.values())
            if len(used) < self.n_concepts:
                sim_masked = sim.clone()
                for u_idx in used:
                    if 0 <= u_idx < self.n_concepts:
                        sim_masked[u_idx] -= 2.5
                win_idx = int(sim_masked.argmax().item())
            else:
                win_idx = int(sim.argmax().item())
            if learn:
                self.concept_word_anchors[word_id] = win_idx
                w_row = 0.15 * self.w_concept[win_idx].to(x_norm.device) + 0.85 * x_norm
                self.w_concept[win_idx] = (w_row / w_row.norm().clamp(min=1e-6)).cpu()
        self.last_winner_concept_idx = win_idx
        if learn:
            cur_sal = float(self.concept_salience[win_idx].item())
            plast_shield = 0.12 if cur_sal > 1.2 else 0.45
            w_row = self.w_concept[win_idx].to(x_norm.device) + plast_shield * (
                x_norm - self.w_concept[win_idx].to(x_norm.device)
            )
            self.w_concept[win_idx] = (w_row / w_row.norm().clamp(min=1e-6)).cpu()
            new_sal = min(5.0, cur_sal * 0.996 + 0.22 * float(salience))
            self.concept_salience[win_idx] = max(
                float(self.concept_salience_floor[win_idx].item()), new_sal
            )
            if new_sal > 0.65:
                self.concept_salience_floor[win_idx] = max(
                    float(self.concept_salience_floor[win_idx].item()),
                    min(4.6, new_sal * 0.86),
                )
            self.concept_valence[win_idx] = (
                0.88 * float(self.concept_valence[win_idx]) + 0.12 * float(valence)
            )
            trace_ref = pre_clause_trace if pre_clause_trace is not None else self.narrative_concept_trace
            self._strengthen_semantic_bridges(
                win_idx, trace_ref, threshold=0.25, gain=0.09,
                reverse_gain=0.80, salience=salience,
            )
            self.w_semantic_graph.copy_(
                torch.maximum(self.w_semantic_graph, self.w_semantic_graph_consolidated)
            )
        c_direct = torch.zeros(self.n_concepts)
        c_direct[win_idx] = 1.0
        base_trace = pre_clause_trace.detach().cpu() if pre_clause_trace is not None else self.narrative_concept_trace
        self.narrative_concept_trace = (0.78 * base_trace + 0.65 * c_direct).clamp(0.0, 1.0)
        bridge_act = (self.w_semantic_graph @ self.narrative_concept_trace).clamp(0.0, 1.0)
        self.last_concept_vec = torch.maximum(
            self.narrative_concept_trace, 0.75 * bridge_act
        ).clamp(0.0, 1.0)
        return win_idx

    def update_concept_cells(self, ec: torch.Tensor, valence: float = 0.0,
                             salience: float = 0.5, learn: bool = True) -> torch.Tensor:
        """Инновация 4 (Quiroga et al. 2005; Conway 2005):
        Формирование инвариантных концептуальных энграмм в медиальной височной доле (MTL),
        реляционного графа автобиографической памяти (w_semantic_graph) и распространения
        активации (Spreading Activation) по семантическим мостам."""
        x = ec.detach().float().mean(0) if ec.dim() == 2 else ec.detach().float()
        x_norm = x / x.norm().clamp(min=1e-6)
        sim = self.w_concept.to(x_norm.device) @ x_norm
        # Конкурентная специализация (Kohonen conscience + защита занятых клеток от перезаписи):
        # если входной паттерн не совпадает близко с уже закреплённой клеткой (sim < 0.84),
        # защищаем зрелые концептуальные клетки (salience > 0.65) от захвата новыми словами!
        if learn and float(sim.max().item()) < 0.84:
            sal_dev = self.concept_salience.to(sim.device)
            committed_shield = ((sal_dev > 0.65) & (sim < 0.84)).float() * 1.25
            sim_sel = sim - 0.14 * sal_dev.clamp(0.0, 2.0) - committed_shield
            win_idx = int(sim_sel.argmax().item())
        else:
            win_idx = int(sim.argmax().item())
        self.last_winner_concept_idx = win_idx

        c_direct = torch.zeros(self.n_concepts, device=x_norm.device)
        c_direct[win_idx] = 1.0
        # Historical second-nearest c_vec was never consumed. The actual
        # halo is computed below from semantic bridges, not from top2.

        if learn and salience > 0.05:
            # Мягкий гомеостатический дрейф неактивных клеток, удерживаемый снизу метапластическим щитом Фузи
            self.concept_salience = torch.maximum(
                self.concept_salience_floor, self.concept_salience * 0.9997
            )
            # Метапластический щит Фузи для уже консолидированных концептуальных прототипов
            cur_sal = float(self.concept_salience[win_idx].item())
            plast_shield = 0.25 if cur_sal > 1.2 else 1.0
            lr_c = 0.12 * min(2.0, float(salience)) * plast_shield
            w_row = self.w_concept[win_idx].to(x_norm.device) + lr_c * (
                x_norm - self.w_concept[win_idx].to(x_norm.device)
            )
            self.w_concept[win_idx] = (w_row / w_row.norm().clamp(min=1e-6)).cpu()
            new_sal = min(5.0, cur_sal * 0.992 + 0.18 * float(salience))
            self.concept_salience[win_idx] = max(
                float(self.concept_salience_floor[win_idx].item()), new_sal
            )
            if new_sal > 0.65:
                self.concept_salience_floor[win_idx] = max(
                    float(self.concept_salience_floor[win_idx].item()),
                    min(4.6, new_sal * 0.85),
                )
            self.concept_valence[win_idx] = (
                0.88 * float(self.concept_valence[win_idx]) + 0.12 * float(valence)
            )
            if 0 <= self.prev_concept_idx < self.n_concepts and self.prev_concept_idx != win_idx:
                self.w_semantic_graph[win_idx, self.prev_concept_idx] = min(
                    2.0,
                    float(self.w_semantic_graph[win_idx, self.prev_concept_idx])
                    + 0.08 * min(2.0, float(salience)),
                )
            # Клаузальное связывание через прямой след narrative_concept_trace:
            # связывает субъект и объект одного предложения ('dragon' <-> 'mountain', 'knight' <-> 'castle')
            # даже если между ними стоят служебные слова ('flew to the')!
            self._strengthen_semantic_bridges(
                win_idx, self.narrative_concept_trace, threshold=0.30, gain=0.08,
                reverse_gain=0.75, salience=salience,
            )
            # Защита консолидированных во сне семантических мостов от стирания
            self.w_semantic_graph.copy_(
                torch.maximum(self.w_semantic_graph, self.w_semantic_graph_consolidated)
            )
            self.prev_concept_idx = win_idx

        # Прямой след концептов текущей клаузы (без рекурсивного подмешивания соседей графа!)
        self.narrative_concept_trace = (
            0.78 * self.narrative_concept_trace + 0.65 * c_direct.cpu()
        ).clamp(0.0, 1.0)
        # Распространение активации по семантическому графу (Spreading Activation, Collins & Loftus 1975):
        # 1-шаговое распространение от прямого следа клаузы поджигает семантически связанные концепты
        bridge_act = (self.w_semantic_graph @ self.narrative_concept_trace).clamp(0.0, 1.0)
        self.last_concept_vec = torch.maximum(
            self.narrative_concept_trace, 0.75 * bridge_act
        ).clamp(0.0, 1.0)
        return self.last_concept_vec

    def _reconcile_episode_epochs(self):
        """Keep the old zero-fill migration, without stale surplus rows."""
        n = len(self.episodes)
        if len(self.episode_epochs) < n:
            self.episode_epochs.extend([0] * (n - len(self.episode_epochs)))
        elif len(self.episode_epochs) > n:
            del self.episode_epochs[n:]

    def _validate_rem_bank(self) -> None:
        from ..research.cam_packed_episode import assert_writable_episode_bank
        assert_writable_episode_bank(self)
        # Legacy checkpoints may contain rank-one populations. Reject a bad
        # bank before aging it or writing semantic/CA3 bridges, and accept a
        # one-sample legacy vector through the same leading-batch convention
        # as SWR. Cosine comparison requires compatible flattened EC widths.
        if len(self.episodes) >= 2:
            ec_populations = []
            ca3_populations = []
            batch_sizes = set()
            priorities = []
            for episode in self.episodes:
                ec = self._episode_population(episode[0], "EC", self.cfg.n_ec, check_finite=False)
                ca3 = self._episode_population(episode[2], "CA3", self.cfg.n_ca3, check_finite=False)
                if ec.shape[0] != ca3.shape[0]:
                    raise ValueError("REM episode EC/CA3 batch mismatch")
                batch_sizes.add(ec.shape[0])
                ec_populations.append(ec)
                ca3_populations.append(ca3)
                error = _finite_sleep_scalar(episode[3], "REM episode error")
                uncertainty = _finite_sleep_scalar(episode[4], "REM episode uncertainty")
                priorities.append(abs(error) + 0.5 * uncertainty)
            if len(batch_sizes) != 1:
                raise ValueError("REM populations must be finite and use compatible batch sizes")
            _validate_replay_arithmetic(ec_populations, phase="REM populations EC", squared_norm=True)
            _validate_replay_arithmetic(ca3_populations, phase="REM populations CA3")
            # The actual REM top-k uses the default torch floating dtype.
            # Finite Python scalars can overflow that representation and
            # collapse distinct candidates into arbitrary infinity ties.
            if not bool(torch.isfinite(torch.tensor(priorities)).all()):
                raise ValueError("REM episode priority must be finite in selection dtype")

    def rem_recombine(self, cortical_bridge_fn=None) -> Dict[str, object]:
        """Инновация 7 (Lewis et al. 2018; Diekelmann & Born 2010; McClelland et al. 1995):
        Фаза REM-сна с Интерливинг-Реплеем (Interleaved Replay):
        при высоком ACh и нулевом NE комбинирует НОВЫЕ эпизоды бодрствования (epoch == 0)
        со СТАРЫМИ консолидированными эпизодами (epoch >= 1), создавая кросс-контекстные
        семантические мосты и защищая старые связи от катастрофического забывания.

        `interleaved_pairs` counts fresh↔old pairings inside hippocampal memory.
        It does not count cortical writes; those happen only when a caller supplies
        `cortical_bridge_fn`. A first REM cycle with only fresh episodes correctly
        reports zero interleaved pairs and marks those episodes old for the next cycle.
        `interleaved_episode_pairs` contains current indices of the actual
        fresh/old sources, allowing another subsystem to consume their traces.
        If a callback removes or alters a source, its stale index is omitted
        and `interleaved_pairs_unresolved` reports that count."""
        if cortical_bridge_fn is not None and not callable(cortical_bridge_fn):
            raise TypeError("REM cortical bridge must be callable")
        self._validate_rem_bank()
        return self._rem_recombine_validated(cortical_bridge_fn)

    def _rem_recombine_validated(self, cortical_bridge_fn=None) -> Dict[str, object]:
        self._reconcile_episode_epochs()
        if len(self.episodes) < 2:
            fresh_count = sum(ep == 0 for ep in self.episode_epochs)
            old_count = sum(ep >= 1 for ep in self.episode_epochs)
            # A single stored episode still survived a REM cycle. Age it even
            # though there is not yet a second episode to form a pair, so an
            # episode recorded before the next sleep can enter the old cohort.
            self.episode_epochs = [ep + 1 for ep in self.episode_epochs]
            return {"rem_chimera_similarity": 0.0, "semantic_bridges": 0.0,
                    "interleaved_pairs": 0, "fresh_episodes": fresh_count,
                    "old_episodes": old_count, "valid_episodes": len(self.episodes),
                    "episodes_aged": len(self.episode_epochs),
                    "interleaved_episode_pairs": []}
        # External bridge callbacks may insert/evict or mutate rows. Pin the
        # EC/CA3 source observations and selection epochs for this phase, just
        # as SWR pins selected sources. Recompute concept projection when a
        # callback is present (it can legitimately update concept weights).
        source_rows = tuple(self.episodes) if cortical_bridge_fn is not None else None
        def cortical_traces(row):
            payload = row[5] if len(row) > 5 and isinstance(row[5], dict) else {}
            return payload.get("cortical_traces")

        def same_bits(a, b):
            return (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                    and a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                    and a.layout == b.layout == torch.strided
                    and torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),
                                    b.detach().reshape(-1).contiguous().view(torch.uint8)))

        def trace_snapshot(row):
            traces = cortical_traces(row)
            if traces is None:
                return None
            if not isinstance(traces, dict) or any(not isinstance(t, torch.Tensor) for t in traces.values()):
                return False  # unknown legacy trace receipt, not a proof of identity
            return {cid: tensor.detach().clone() for cid, tensor in traces.items()}

        def same_traces(row, snapshot):
            current = cortical_traces(row)
            if snapshot is None:
                return current is None
            return (isinstance(snapshot, dict) and isinstance(current, dict)
                    and snapshot.keys() == current.keys()
                    and all(same_bits(current[cid], value) for cid, value in snapshot.items()))

        if source_rows is not None:
            replay_rows = [(e[0].detach().clone(), e[1], e[2].detach().clone(), *e[3:])
                           for e in source_rows]
            trace_receipts = [trace_snapshot(e) for e in source_rows]
            replay_epochs = list(self.episode_epochs)
        else:
            replay_rows, replay_epochs = self.episodes, self.episode_epochs
        # Preserve the individual scalar reduction (no changed accumulation
        # order) while transferring all validity receipts together.
        ec_activity = torch.stack([e[0].abs().mean() for e in replay_rows]).tolist()
        valid_indices = [idx for idx, activity in enumerate(ec_activity) if float(activity) > 1e-4]
        if len(valid_indices) < 2:
            valid_indices = list(range(len(replay_rows)))

        # Разделяем эпизоды на новые (текущая эпоха бодрствования) и старые (консолидированные в прошлых снах)
        fresh_idx = [i for i in valid_indices if replay_epochs[i] == 0]
        old_idx = [i for i in valid_indices if replay_epochs[i] >= 1]

        errs = torch.tensor([
            abs(replay_rows[idx][3]) + 0.5 * replay_rows[idx][4]
            for idx in valid_indices
        ])
        top_k = min(len(valid_indices), max(2, (len(valid_indices) + 1) // 2))
        top_local = errs.topk(top_k).indices.tolist()
        cand_idx = [valid_indices[i] for i in top_local]
        # Обязательно включаем представителей старых эпох для Interleaved Replay!
        if old_idx:
            old_sorted = sorted(old_idx, key=lambda idx: abs(replay_rows[idx][3]) + 0.5 * replay_rows[idx][4], reverse=True)
            for oi in old_sorted[:max(2, top_k // 2)]:
                if oi not in cand_idx:
                    cand_idx.append(oi)

        n_pairs = min(10, max(2, len(cand_idx)))
        sim_sum = 0.0
        chimera_act_sum = 0.0
        interleaved_pairs = 0
        interleaved_episode_pairs = []
        # Without an external bridge callback, concept vectors and stored EC
        # tensors are unchanged through this loop. Cache the exact scalar
        # projection/argmax, not an approximate batched GEMM.
        concept_cache = {} if cortical_bridge_fn is None else None
        def concept_for(index):
            if concept_cache is None:
                return self.concept_idx_for_ec(replay_rows[index][0])
            if index not in concept_cache:
                concept_cache[index] = self.concept_idx_for_ec(replay_rows[index][0])
            return concept_cache[index]
        for p_idx in range(n_pairs):
            is_interleaved = bool(fresh_idx and old_idx and p_idx % 2 == 0)
            if is_interleaved:
                # Явный Interleaved Replay: связываем новый сюжет со старым сюжетом!
                i_a = fresh_idx[p_idx % len(fresh_idx)]
                pool_b = old_idx
            else:
                i_a = cand_idx[p_idx % len(cand_idx)]
                pool_b = cand_idx
            ec_a, _, ca3_a, err_a, _ = replay_rows[i_a][:5]
            c_a = concept_for(i_a)
            i_b = max(
                pool_b,
                key=lambda idx: (
                    (20.0 if concept_for(idx) != c_a else 0.0)
                    + (12.0 if replay_epochs[idx] != replay_epochs[i_a] else 0.0)
                    + abs(idx - i_a)
                    + 0.5 * abs(replay_rows[idx][3])
                ),
            )
            if is_interleaved:
                interleaved_pairs += 1
                interleaved_episode_pairs.append({
                    "fresh_episode_index": int(i_a),
                    "old_episode_index": int(i_b),
                })
            ec_b, _, ca3_b, err_b, _ = replay_rows[i_b][:5]
            c_b = concept_for(i_b)

            # Химерная суперпозиция (50% эпизод A + 50% эпизод B)
            chimera_ec = 0.5 * ec_a + 0.5 * ec_b
            chimera_ca3 = ((0.5 * ca3_a + 0.5 * ca3_b) > 0.4).float()
            sim_ab = float(torch.nn.functional.cosine_similarity(
                ec_a.flatten().unsqueeze(0), ec_b.flatten().unsqueeze(0)
            ).abs().item())
            sim_sum += sim_ab
            chimera_act_sum += float(chimera_ca3.mean().item())
            # Связываем концепты обоих эпизодов в семантическом графе Я-Схемы
            if c_a != c_b:
                self.w_semantic_graph[c_b, c_a] = min(2.0, float(self.w_semantic_graph[c_b, c_a]) + 0.35)
                self.w_semantic_graph[c_a, c_b] = min(2.0, float(self.w_semantic_graph[c_a, c_b]) + 0.35)
            # Консолидация значимости и метапластического щита воспроизводимых во сне концептов
            for c_rep in (c_a, c_b):
                s_rep = min(5.0, float(self.concept_salience[c_rep].item()) + 0.04)
                self.concept_salience[c_rep] = s_rep
                if s_rep > 0.65:
                    self.concept_salience_floor[c_rep] = max(
                        float(self.concept_salience_floor[c_rep].item()),
                        min(4.6, s_rep * 0.88),
                    )
            # Межэпизодный мост в CA3
            p_a = ca3_a.mean(0) if ca3_a.ndim == 2 else ca3_a
            p_b = ca3_b.mean(0) if ca3_b.ndim == 2 else ca3_b
            dw_rem = torch.outer(p_b, p_a) / max(1.0, float(p_b.abs().sum().item()))
            dw_rem.fill_diagonal_(0.0)
            self.w_ca3_seq = (self.w_ca3_seq + 0.03 * dw_rem).clamp(-1.0, 1.0)
            if cortical_bridge_fn is not None:
                cortical_bridge_fn(chimera_ec, 0.5 * (abs(err_a) + abs(err_b)))

        # Консолидируем все существующие семантические мосты в защищённый каркас долговременной памяти
        # и помечаем все текущие эпизоды как пережившие ещё один цикл сна
        self.w_semantic_graph.copy_(
            torch.maximum(self.w_semantic_graph, self.w_semantic_graph_consolidated)
        )
        self.w_semantic_graph_consolidated.copy_(
            torch.maximum(self.w_semantic_graph_consolidated, self.w_semantic_graph * 0.96)
        )
        # Returning stale list indices would mislabel downstream cortical
        # traces. Remap surviving unchanged EC/CA3 source rows to their current
        # unique identities, and explicitly omit missing/altered ones. No
        # arbitrary callback rollback is promised.
        unresolved_pairs = 0
        if source_rows is not None:
            live_counts = Counter(id(e) for e in self.episodes)
            live_positions = {id(e): i for i, e in enumerate(self.episodes) if live_counts[id(e)] == 1}
            live_pairs = []
            for pair in interleaved_episode_pairs:
                indices = [pair["fresh_episode_index"], pair["old_episode_index"]]
                live = [live_positions.get(id(source_rows[i])) for i in indices]
                if (any(i is None for i in live) or any(
                        not same_bits(self.episodes[j][0], replay_rows[i][0])
                        or not same_bits(self.episodes[j][2], replay_rows[i][2])
                        or not same_traces(self.episodes[j], trace_receipts[i])
                        for i,j in zip(indices,live))):
                    unresolved_pairs += 1
                    continue
                live_pairs.append({"fresh_episode_index": live[0], "old_episode_index": live[1]})
            interleaved_episode_pairs = live_pairs
            self._reconcile_episode_epochs()
        self.episode_epochs = [ep + 1 for ep in self.episode_epochs]
        result = {
            "rem_chimera_similarity": round(sim_sum / max(1, n_pairs), 4),
            "semantic_bridges": float((self.w_semantic_graph > 0.05).sum().item()),
            "chimera_ca3_active": round(chimera_act_sum / max(1, n_pairs), 4),
            "interleaved_pairs": interleaved_pairs,
            "interleaved_episode_pairs": interleaved_episode_pairs,
            "fresh_episodes": len(fresh_idx),
            "old_episodes": len(old_idx),
            "valid_episodes": len(valid_indices),
            "episodes_aged": len(self.episode_epochs),
        }
        if unresolved_pairs:
            result["interleaved_pairs_unresolved"] = unresolved_pairs
        return result

    def dg_to_ca3_sparse(self, dg: torch.Tensor) -> torch.Tensor:
        """Project the configured DG winners without a dense matrix multiply."""
        k = min(dg.shape[-1], max(1, int(self.cfg.dg_sparsity * self.cfg.n_dg)))
        values, indices = dg.topk(k, dim=-1)
        weights = self.w_dg_ca3[:, indices]
        return (weights * values.unsqueeze(0)).sum(dim=-1).movedim(0, -1)

    def _prepare_waking_ec(self, ec_in: torch.Tensor, *, check_finite=True) -> torch.Tensor:
        self._check_native_vector(ec_in, self.cfg.n_ec, self.w_in_ec, "Waking EC input",
                                  check_finite=check_finite)
        if ec_in.ndim not in (1, 2):
            raise ValueError("Waking EC input must be a vector or [batch, coordinate]")
        return ec_in.unsqueeze(0) if ec_in.ndim == 1 else ec_in

    def step(self, ec_in: torch.Tensor, ach: float, adenosine: float,
             learn: bool = True, valence: float = 0.0,
             salience_boost: float = 0.0) -> HippoOut:
        """Бодрствование: кодирование/извлечение по θ-фазе; сон: SWR-реплей."""
        _validate_waking_scalars(ach, adenosine, valence, salience_boost)
        if not isinstance(learn, bool):
            raise TypeError("Waking learn flag must be bool")
        return self._step_from_ec(self._prepare_waking_ec(ec_in), ach, adenosine,
                                  learn=learn, valence=valence, salience_boost=salience_boost)

    def _step_from_ec(self, ec_in, ach, adenosine, *, learn, valence, salience_boost):
        from ziwago.research.cam_sensory_anchor import (sensory_preflight, sensory_read_if_scoped,
                                                        sensory_write_after_native)
        from ziwago.research.cam_ca3_gap import (gap_begin_if_scoped, gap_after_store_if_scoped,
                                                gap_finish_if_scoped)
        from ziwago.research.cam_ca3_auto_writer import auto_begin_if_scoped, auto_finish_if_scoped
        sensory_scope = sensory_preflight(self, ec_in, learn)
        gap_scope = gap_begin_if_scoped(self, ec_in, learn)
        auto_scope = auto_begin_if_scoped(self, ec_in, learn)
        from ziwago.research.cam_native_cue_guard import begin_cue_read_if_scoped
        begin_cue_read_if_scoped(self,learn)
        self.tick_n += 1
        if not learn:
            # Sequence weights are learned only across uninterrupted learning
            # observations. A read-only physical event breaks that adjacency.
            self.reset_ca3_sequence()
        self._ach = ach
        # ACh-аденозиновая оппозиция (Hasselmo 1999): высокий аденозин = режим recall,
        # а не кодирования. Раньше аргумент adenosine принимался и игнорировался.
        ado = float(max(0.0, min(1.0, float(adenosine))))
        self.adenosine = ado
        encode_gain = max(0.25, 1.0 - 0.75 * ado)
        self.last_encode_gain = encode_gain
        if learn and self.tick_n % self.cfg.neurogenesis_period == 0:
            self.neurogenesis()
        # RMS-нормировка входа EC (Genesis EntorhinalCortex): разные амплитуды
        # спайков коры не схлопываются в одну и ту же фазу сетки
        ec_base = self.encode_ec(ec_in, ach=ach)
        theta = self.theta_osc()
        enc_gate = (0.5 * (1.0 + theta)
                    * (0.5 + 0.5 * float(max(0.0, min(1.0, ach))))
                    * encode_gain)
        ec = ec_base * (0.6 + 0.4 * enc_gate)
        # A read-only/retrieval pass may compute a DG code, but it does not
        # rewrite the long-lived usage ledger that controls future cell birth.
        dg = self.dg_code(ec, track_usage=learn)
        ca3_raw = torch.relu(self.dg_to_ca3_sparse(dg))
        # ACh + θ-гейт режимов (Hasselmo): пик θ и высокий ACh = encode, спад = recall
        ach_gain = float(torch.clamp(torch.tensor(ach), 0.0, 1.0))
        ca3 = ca3_raw * (0.5 + 0.5 * ach_gain)
        ca3_full = self.ca3_retrieve(ca3)
        ca3_full = sensory_read_if_scoped(self, sensory_scope, ec_in, ec_base, dg, ca3, ca3_full)
        # CA1-компаратор: CA3-реконструкция vs прямой EC_III-вход
        recon = ca3_full @ self.w_ca3_ca1.t() + ec @ self.w_ec_ca1.t()
        mismatch = float((recon - ec).pow(2).mean())
        burst_da = float(mismatch > self.cfg.ca1_threshold) * min(
            1.0, mismatch / self.cfg.ca1_threshold)
        burst_ne = burst_da * 0.8
        # Novelty is evaluated against the pre-observation CA3 state. The
        # current pattern is committed only after the comparator has produced
        # its same-tick teaching/modulatory signal.
        if learn:
            self.ca3_store(ca3)
            gap_after_store_if_scoped(self, gap_scope, ca3)
        # Обновляем Концептуальные Клетки MTL и Автобиографический Семантический Граф (ровно 1 раз за шаг!)
        self.update_concept_cells(
            ec_base, valence=valence,
            salience=0.35 + burst_da + salience_boost,
            learn=learn,
        )
        replayed: List[int] = []
        # Контекст эпизода: медленная EMA входа EC (отдельная модальность адреса)
        self._context_ema = 0.7 * self._context_ema + 0.3 * ec_base.detach().mean(0)
        sensory_write_after_native(self, sensory_scope, ec_in, ec_base, dg, ca3, mismatch)
        gap_finish_if_scoped(self, gap_scope)
        auto_finish_if_scoped(self, auto_scope)
        return HippoOut(ec=ec_base, dg=dg, ca3=ca3_full, ca1_out=recon,
                        mismatch=mismatch, vta_da_burst=burst_da,
                        lc_ne_burst=burst_ne, replayed=replayed,
                        adenosine=ado, encode_gain=encode_gain, ec_gated=ec)

    def modality_codes(self, ec: torch.Tensor, dg: Optional[torch.Tensor] = None,
                       ca3: Optional[torch.Tensor] = None, *,
                       context: Optional[torch.Tensor] = None,
                       track_usage: bool = False) -> List[Tuple[int, ...]]:
        """4 РАЗНЫЕ модальности одного эпизода — адрес в 4 шардах VSA-DHT.

        Раньше все три шарда строились из ОДНОГО вектора `ec` (разные смещения
        сэмплирования — это не другая модальность), и «мультимодальный» поиск
        фактически шёл по двум шардам. Теперь:
          0 — EC (мгновенный вход),
          1 — DG (паттерн-сепарированный код),
          2 — CA3 (выход трисинаптического контура),
          3 — контекст (`_context_ema`, медленная история EC).
        """
        ec_b = ec.detach().float()
        if ec_b.dim() == 1:
            ec_b = ec_b.unsqueeze(0)
        if dg is None:
            dg = self.dg_code(ec_b, track_usage=track_usage)
        if ca3 is None:
            ca3 = torch.relu(dg @ self.w_dg_ca3.t())
        if context is None:
            temporal = self._context_ema.to(ec_b.device).float().unsqueeze(0)
        else:
            if (not isinstance(context, torch.Tensor) or context.layout != torch.strided
                    or context.is_complex() or context.dtype == torch.bool):
                raise ValueError("episode context must be a real dense vector")
            temporal = context.detach().to(ec_b.device).float().flatten().unsqueeze(0)
            if (temporal.shape[-1] != self.cfg.n_ec
                    or not bool(torch.isfinite(temporal).all())):
                raise ValueError("episode context must be a finite vector with EC width")
        dht = self.vsa_dht
        return dht.vector_to_block_codes(((ec_b, 0), (dg, 1), (ca3, 2), (temporal, 3)))

    def check_language_owner_addresses(self, candidates) -> Dict[int, bool]:
        """Check recalled owners against the existing address/bound receipt.

        ``candidates`` is a sequence of (episode_index, episode_row, live_id).
        A matching quantized address is only evidence of consistency, NOT a
        proof of semantic identity: collisions remain possible. Older records
        without explicit temporal context verify the three observed populations
        only; the current context is never substituted for historical context.
        No index, role basis, payload or state is changed.
        """
        dht = self.vsa_dht
        results = {}
        prepared = []
        requests = []
        for index, episode, episode_id in candidates:
            results[index] = False
            try:
                payload = episode[5]
                context = payload.get("query_context")
                values = list(episode[:3])
                if context is not None:
                    if not isinstance(context, torch.Tensor) or context.numel() != self.cfg.n_ec:
                        continue
                    values.append(context)
                if any(not isinstance(v, torch.Tensor) or v.layout != torch.strided
                       or v.numel() == 0 or not v.is_floating_point() for v in values):
                    continue
                count = len(values)
                bound, _ = dht.episodes_vsa[episode_id]
                if len(bound) < count or len(dht.role_codes) < count:
                    continue
                if any(len(bound[i]) != dht.n_blocks or len(dht.role_codes[i]) != dht.n_blocks
                       for i in range(count)):
                    continue
                expected = tuple(dht.unbind(bound[i], dht.role_codes[i]) for i in range(count))
                stored = getattr(dht, "episode_slot_codes", {}).get(episode_id)
                if stored is not None and (len(stored) < count or
                        tuple(tuple(c) for c in stored[:count]) != expected):
                    continue
                start = len(requests)
                requests.extend((v, i) for i, v in enumerate(values))
                prepared.append((index, start, count, expected))
            except (TypeError, ValueError, IndexError, KeyError, RuntimeError, OverflowError):
                continue
        # One malformed legacy row must not suppress all other independent
        # owners. Normal native receipts use the amortized batch path.
        try:
            actual = dht.vector_to_block_codes(requests)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            for index, start, count, expected in prepared:
                try:
                    actual_row = dht.vector_to_block_codes(requests[start:start+count])
                    results[index] = tuple(actual_row) == expected
                except (TypeError, ValueError, RuntimeError, OverflowError):
                    pass
        else:
            for index, start, count, expected in prepared:
                results[index] = tuple(actual[start:start+count]) == expected
        return results

    def _episode_population(self, value, name, width, *, check_finite=True):
        """Validate a native replay population before it can enter the index."""
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or not value.is_floating_point() or value.ndim not in (1, 2)
                or value.shape[-1] != width or value.numel() == 0
                or value.dtype != self.w_ca3_seq.dtype or value.device != self.w_ca3_seq.device
                or (check_finite and not bool(torch.isfinite(value).all()))):
            raise ValueError(f"episode {name} must match the finite native population width/device/dtype {width}")
        # Replay/REM consume the leading batch axis, including one sample.
        return value.unsqueeze(0) if value.ndim == 1 else value

    def store_episode(self, ec: torch.Tensor, dg: torch.Tensor,
                      ca3: torch.Tensor, error: float,
                      uncertainty: float, da_tag: float = 0.0,
                      concepts: Optional[List[str]] = None,
                      language_payload: Optional[Dict[str, object]] = None,
                      context: Optional[torch.Tensor] = None, *,
                      chronology: Optional[Dict[str, object]] = None) -> bool:
        from ..research.cam_packed_episode import assert_writable_episode_bank
        assert_writable_episode_bank(self)
        ec = self._episode_population(ec, "EC", self.cfg.n_ec)
        dg = self._episode_population(dg, "DG", self.cfg.n_dg)
        ca3 = self._episode_population(ca3, "CA3", self.cfg.n_ca3)
        if ec.shape[0] != dg.shape[0] or ec.shape[0] != ca3.shape[0]:
            raise ValueError("episode populations must use the same batch size")
        error = _finite_sleep_scalar(error, "episode error")
        uncertainty = _finite_sleep_scalar(uncertainty, "episode uncertainty")
        da_tag = _finite_sleep_scalar(da_tag, "episode DA tag")
        if uncertainty < 0 or not math.isfinite(error * (1.0 + da_tag)):
            raise ValueError("invalid episode uncertainty or tagged error")
        chronology = _validate_episode_chronology(chronology) if chronology is not None else None
        if chronology is not None:
            ck = _chronology_key(chronology)
            if any(_chronology_key(old) == ck for ep in self.episodes
                   if (old := _episode_chronology(ep)) is not None):
                raise ValueError("Duplicate observed trajectory step")
        payload = None
        if language_payload is not None and not isinstance(language_payload, dict):
            raise ValueError("language_payload must be a mapping")
        if language_payload:
            query = language_payload.get("query")
            target_ids = language_payload.get("target_ids")
            key = language_payload.get("key")
            if not valid_language_replay_payload(language_payload) or key is None:
                raise ValueError("language_payload requires a finite 64-wide query, nonnegative integer target_ids, and a stable key")
            payload = {
                "query": query.detach().float().flatten().clone(),
                "target_ids": [_language_token_identity(t) for t in target_ids],
                "key": str(key),
                "concepts": [str(c) for c in (concepts or [])],
            }
            receipt = language_payload.get("learning_receipt")
            if receipt is not None:
                if not isinstance(receipt, dict):
                    raise ValueError("learning_receipt must be a mapping")
                # Receipts are persisted knowledge metadata, not a reference
                # to a mutable caller/report object (e.g. cue_sites lists).
                copied_receipt = deepcopy(receipt)
                position = copied_receipt.get("target_position")
                target_id = copied_receipt.get("target_token_id")
                prefix_ids = copied_receipt.get("prefix_ids")
                status = copied_receipt.get("loss_status")
                loss = copied_receipt.get("loss")
                if (not isinstance(position, int) or isinstance(position, bool) or position < 0
                        or not isinstance(target_id, int) or isinstance(target_id, bool) or target_id < 0
                        or not isinstance(prefix_ids, (list, tuple))
                        or any(not isinstance(t, int) or isinstance(t, bool) or t < 0
                               for t in prefix_ids)
                        or status not in {"scored", "eventless", "not_computed_by_scope", "not_updated"}
                        or (loss is not None and
                            (not isinstance(loss, (int, float)) or not math.isfinite(float(loss))
                             or float(loss) < 0.0))):
                    raise ValueError("learning_receipt has invalid target or loss provenance")
                copied_receipt["prefix_ids"] = [int(t) for t in prefix_ids]
                copied_receipt["loss"] = None if loss is None else float(loss)
                # A replay episode is their whole response window. The
                # terminal receipt must identify its actual last target, not
                # an unrelated token, previous credit or mismatched prefix.
                if (position != len(payload["target_ids"]) - 1
                        or target_id != payload["target_ids"][-1]
                        or copied_receipt["prefix_ids"] != payload["target_ids"][:-1]
                        or (status == "scored") != (loss is not None)):
                    raise ValueError("learning_receipt contradicts the stored terminal target or loss")
                offset = copied_receipt.get("window_offset")
                event_id = copied_receipt.get("event_id")
                sites = copied_receipt.get("cue_sites")
                if (("window_offset" in copied_receipt and (type(offset) is not int or offset < 0))
                        or ("event_id" in copied_receipt and
                            (not isinstance(event_id, str) or not event_id.strip()))
                        or ("event_position" in copied_receipt and
                            (type(copied_receipt["event_position"]) is not int or type(offset) is not int
                             or copied_receipt["event_position"] != offset + position))
                        or (sites is not None and
                            (not isinstance(sites, (list, tuple))
                             or any(not isinstance(site, str) or not site for site in sites)))
                        or (sites and (offset != 0 or not isinstance(event_id, str) or not event_id.strip()))):
                    raise ValueError("learning_receipt has invalid sensory locator provenance")
                # Indexed sensory onsets require a usable cortical query;
                # zero query is still permitted for non-indexed legacy replay.
                if copied_receipt.get("window_offset") == 0 and copied_receipt.get("cue_sites"):
                    norm = payload["query"].norm()
                    if (not bool(torch.isfinite(payload["query"]).all())
                            or not bool(torch.isfinite(norm)) or not bool(norm)):
                        raise ValueError("Indexed language onset requires a finite nonzero query")
                payload["learning_receipt"] = copied_receipt
            payload_context = language_payload.get("query_context", context)
            if payload_context is not None:
                if (not isinstance(payload_context, torch.Tensor)
                        or payload_context.layout != torch.strided
                        or payload_context.is_complex() or payload_context.dtype == torch.bool
                        or payload_context.numel() != self.cfg.n_ec):
                    raise ValueError("query_context must be a finite real vector with EC width")
                payload_context = payload_context.detach().float().flatten()
                if not bool(torch.isfinite(payload_context).all()):
                    raise ValueError("query_context must be finite in storage dtype")
                payload["query_context"] = payload_context.clone()
                context = payload["query_context"]
            query_ca3_prediction = language_payload.get(
                "query_ca3_prediction", language_payload.get("query_ca3_pattern"))
            if query_ca3_prediction is not None:
                if (not isinstance(query_ca3_prediction, torch.Tensor)
                        or query_ca3_prediction.layout != torch.strided
                        or query_ca3_prediction.is_complex()
                        or query_ca3_prediction.dtype == torch.bool):
                    raise ValueError("query_ca3_prediction must be a real dense tensor when provided")
                query_ca3_prediction = query_ca3_prediction.detach().float().flatten()
                if (query_ca3_prediction.numel() != ca3.numel()
                        or not bool(torch.isfinite(query_ca3_prediction).all())):
                    raise ValueError(
                        "query_ca3_prediction must be finite and match the episode CA3 width")
                payload["query_ca3_prediction"] = query_ca3_prediction.clone()
            raw_traces = language_payload.get("cortical_traces", {})
            if raw_traces is not None:
                if not isinstance(raw_traces, dict):
                    raise ValueError("cortical_traces must map column ids to activity tensors")
                traces = {}
                for raw_cid, activity in raw_traces.items():
                    # Column identity is a discrete address, never a lossy
                    # numeric cast. Preserve decimal-string legacy spellings
                    # but refuse two source entries claiming one column.
                    try:
                        if isinstance(raw_cid, bool):
                            raise ValueError("Boolean cortical column ID")
                        cid = (int(raw_cid) if isinstance(raw_cid, str) and raw_cid.isdecimal()
                               else operator.index(raw_cid))
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError("cortical column ID must be a nonnegative integer") from exc
                    if cid < 0 or cid in traces:
                        raise ValueError("Negative or duplicate cortical column ID")
                    if (not isinstance(activity, torch.Tensor) or activity.layout != torch.strided
                            or activity.is_complex() or activity.dtype == torch.bool or activity.numel() == 0):
                        raise ValueError("cortical activity trace must be a nonempty real tensor")
                    trace = activity.detach().float().flatten()
                    if not bool(torch.isfinite(trace).all()):
                        raise ValueError("cortical activity traces must be finite")
                    traces[cid] = trace.clone()
                payload["cortical_traces"] = traces
        # Rebuild for all writes, including a non-language episode that may
        # evict a language payload after an older snapshot replaced the list.
        if (getattr(self, "_episode_keys_owner_id", None) != id(self.episodes)
                or not isinstance(getattr(self, "_episode_keys", None), set)):
            self._episode_keys = {
                str(key) for ep in self.episodes
                if len(ep) > 5 and isinstance(ep[5], dict)
                and (key := ep[5].get("key")) is not None
            }
            self._episode_keys_owner_id = id(self.episodes)
        if payload is not None and payload["key"] in self._episode_keys:
            return False
        # Preflight the real DHT write before changing the replay buffer. A
        # malformed address or metadata must not leave a half-stored episode.
        dht = getattr(self, "vsa_dht", None)
        slot_codes = None
        if dht is not None:
            slot_codes = self.modality_codes(ec, dg, ca3, context=context)
            slot_codes, dht_salience, dht_mismatch = dht._validate_episode_write(
                slot_codes, float(abs(error) * (1.0 + da_tag)), float(uncertainty), concepts)
        # DA-тег: дофаминовый бёрст помечает значимые эпизоды —
        # повышает их приоритет в SWR-реплее (вспоминание важного).
        episode = (ec.detach().clone(), dg.detach().clone(),
                   ca3.detach().clone(), float(error) * (1.0 + da_tag),
                   float(uncertainty))
        if chronology is not None:
            episode = (*episode, payload, chronology)
        elif payload is not None:
            episode = (*episode, payload)
        self._reconcile_episode_epochs()
        self.episodes.append(episode)
        if payload is not None and (key := payload.get("key")) is not None:
            self._episode_keys.add(key)
        self.episode_epochs.append(0)
        if len(self.episodes) > self.max_episodes:
            # Вместо слепого удаления самого первого якорного эпизода (FIFO),
            # удаляем наименее значимый эпизод из первой половины буфера, сохраняя опорные воспоминания!
            half = max(1, len(self.episodes) // 2)
            drop_idx = min(range(half), key=lambda i: abs(self.episodes[i][3]) + 0.5 * self.episodes[i][4])
            dropped = self.episodes.pop(drop_idx)
            self.episode_epochs.pop(drop_idx)
            # Replay capacity and the longer-lived DHT index are independent.
            # Only resident payloads may suppress duplicate language writes.
            dropped_key = dropped[5].get("key") if len(dropped) > 5 and isinstance(dropped[5], dict) else None
            if dropped_key is not None and not any(
                    len(ep) > 5 and isinstance(ep[5], dict)
                    and ep[5].get("key") is not None
                    and str(ep[5]["key"]) == str(dropped_key) for ep in self.episodes):
                self._episode_keys.discard(str(dropped_key))
        if hasattr(self, "vsa_dht") and self.vsa_dht is not None:
            # Адрес строится из того же конвейера, что и запрос (modality_codes),
            # иначе модальности записи и чтения расходятся и шард не срабатывает.
            dht_at_capacity = len(self.vsa_dht.episodes_vsa) >= self.vsa_dht.shard_capacity
            from ..research.cam_dht_chronology import dht_store_provenance_if_scoped
            with dht_store_provenance_if_scoped(self, chronology):
                dht_id = self.vsa_dht.store_composite_episode(
                    slot_codes,
                    salience=dht_salience,
                    ca1_mismatch=dht_mismatch,
                    concepts=concepts,
                )
            if payload is not None:
                payload["dht_episode_id"] = dht_id
            if dht_at_capacity:
                # The DHT may evict on its own capacity. Do not remove the
                # underlying replay episode or invent a new semantic link.
                live_ids = self.vsa_dht.episodes_vsa
                for ep in self.episodes:
                    if len(ep) > 5 and isinstance(ep[5], dict):
                        pl = ep[5]
                        if "dht_episode_id" in pl and pl["dht_episode_id"] not in live_ids:
                            pl.pop("dht_episode_id")
        return True

    def repair_language_episode_dht_links(self) -> Dict[str, object]:
        """Restore DHT IDs omitted by legacy episode snapshots.

        Language payloads are decoded from DHT recall IDs. A legacy payload
        without its `dht_episode_id` can remain physically stored forever while
        being invisible to Pool C. Reuse an exact EC/DG/CA3 address when it is
        unique; otherwise register a fresh DHT address for that episode. This
        migration changes only the index/link metadata, not neural weights.
        Valid explicit ownership is reserved first. Contested IDs and capacity
        limits leave unresolved links reported rather than silently evicting.
        """
        from ..research.cam_packed_episode import assert_writable_episode_bank
        assert_writable_episode_bank(self)
        dht = getattr(self, "vsa_dht", None)
        if dht is None:
            return {"status": "unavailable", "reason": "missing_vsa_dht"}
        episodes = list(getattr(self, "episodes", []))
        linked = created = ambiguous = invalid = legacy_context_unavailable = 0
        existing_by_prefix: Dict[Tuple[Tuple[int, ...], ...], List[int]] = {}
        existing_by_address: Dict[Tuple[Tuple[int, ...], ...], List[int]] = {}
        for raw_id, slot_codes in getattr(dht, "episode_slot_codes", {}).items():
            if len(slot_codes) < 3:
                continue
            prefix = tuple(tuple(int(value) for value in code) for code in slot_codes[:3])
            existing_by_prefix.setdefault(prefix, []).append(int(raw_id))
            if len(slot_codes) >= 4:
                address = tuple(tuple(int(value) for value in code) for code in slot_codes[:4])
                existing_by_address.setdefault(address, []).append(int(raw_id))

        # First resolve and reserve all valid explicit links, independently of
        # episode list order. A legacy record must never steal a known owner.
        prepared = []
        explicit_claims: Dict[int, List[int]] = {}
        for episode in episodes:
            payload = episode[5] if len(episode) > 5 and isinstance(episode[5], dict) else None
            if payload is None:
                continue
            raw_id = payload.get("dht_episode_id")
            try:
                # Preserve legacy decimal string IDs, but never truncate a
                # floating value or interpret a boolean as an owner identity.
                episode_id = (None if raw_id is None or isinstance(raw_id, bool)
                              else int(raw_id) if isinstance(raw_id, str)
                              else operator.index(raw_id))
            except (TypeError, ValueError, OverflowError):
                episode_id = None
            ec, dg, ca3 = episode[:3]
            try:
                query_context = payload.get("query_context")
                legacy_context_unavailable += int(query_context is None)
                if query_context is not None and not isinstance(query_context, torch.Tensor):
                    raise ValueError("Invalid query context")
                slot_codes = self.modality_codes(ec, dg, ca3, context=query_context)
                prefix = tuple(tuple(int(value) for value in code) for code in slot_codes[:3])
                address = tuple(tuple(int(value) for value in code) for code in slot_codes[:4])
                identity = address if query_context is not None else prefix
            except (TypeError, ValueError, RuntimeError, OverflowError):
                invalid += 1
                payload.pop("dht_episode_id", None)
                continue
            codebook = existing_by_address if query_context is not None else existing_by_prefix
            matches = [candidate for candidate in codebook.get(identity, [])
                       if candidate in dht.episodes_vsa]
            valid_id = episode_id if episode_id in matches else None
            i = len(prepared)
            if valid_id is not None:
                explicit_claims.setdefault(valid_id, []).append(i)
            prepared.append((episode, payload, slot_codes, matches, valid_id))

        # Multiple explicit claims with matching addresses have no recoverable
        # authoritative owner. Reserve the disputed ID, never assign it by order.
        claimed_ids = set(explicit_claims)
        ambiguous_explicit_ids = sum(len(owners) > 1 for owners in explicit_claims.values())
        outstanding = {}
        for i, (episode, payload, slot_codes, matches, valid_id) in enumerate(prepared):
            if valid_id is not None and len(explicit_claims[valid_id]) == 1:
                payload["dht_episode_id"] = valid_id
                continue
            payload.pop("dht_episode_id", None)
            if valid_id is not None:
                # Explicit contested claims are not migrated to guessed owners.
                continue
            for candidate in matches:
                if candidate not in claimed_ids:
                    outstanding.setdefault(candidate, []).append(i)

        capacity_skipped = 0
        for i, (episode, payload, slot_codes, matches, valid_id) in enumerate(prepared):
            if valid_id is not None:
                continue
            available = [candidate for candidate in matches if candidate not in claimed_ids
                         and candidate in dht.episodes_vsa]
            if len(available) == 1 and len(outstanding[available[0]]) == 1:
                episode_id = available[0]
                linked += 1
            else:
                ambiguous += int(len(available) > 1 or any(len(outstanding[c]) > 1 for c in available))
                # Repair is not a normal live write. At capacity, leave an
                # unlinked record explicitly rather than evict a valid owner or
                # an unrelated DHT-only memory during a metadata migration.
                if len(dht.episodes_vsa) >= dht.shard_capacity:
                    capacity_skipped += 1
                    continue
                try:
                    error = float(episode[3]) if len(episode) > 3 else 0.0
                    uncertainty = float(episode[4]) if len(episode) > 4 else 0.0
                    episode_id = int(dht.store_composite_episode(
                        slot_codes,
                        salience=abs(error),
                        ca1_mismatch=uncertainty,
                        concepts=list(payload.get("concepts", [])),
                    ))
                except (TypeError, ValueError, OverflowError):
                    invalid += 1
                    continue
                created += 1
            payload["dht_episode_id"] = episode_id
            claimed_ids.add(episode_id)

        return {
            "status": "completed",
            "language_payloads": sum(
                1 for episode in episodes
                if len(episode) > 5 and isinstance(episode[5], dict)),
            "linked_to_existing_dht": linked,
            "new_dht_entries": created,
            "ambiguous_existing_prefixes": ambiguous,
            "ambiguous_explicit_ids": ambiguous_explicit_ids,
            "capacity_skipped": capacity_skipped,
            "invalid_episodes": invalid,
            "legacy_context_unavailable": legacy_context_unavailable,
            "unlinked_remaining": sum(
                1 for episode in episodes
                if len(episode) > 5 and isinstance(episode[5], dict)
                and episode[5].get("dht_episode_id") not in getattr(dht, "episodes_vsa", {})),
            "weights_changed": False,
        }

    def _prepare_swr_replay(self, learn: bool):
        """Validate priorities/populations without mutating state or drawing RNG."""
        n_ep = len(self.episodes)
        # Malformed legacy rows must fail before callbacks, RNG selection or
        # synaptic writes, not partway through a transition outer product.
        populations = ([self._episode_population(e[2], "CA3", self.cfg.n_ca3, check_finite=False)
                        for e in self.episodes] if learn and n_ep > 1 else None)
        if populations is not None:
            _validate_replay_arithmetic(populations, phase="SWR CA3")
        errs = torch.tensor([abs(e[3]) + self.cfg.replay_beta_unc * e[4]
                             for e in self.episodes])
        if not bool(torch.isfinite(errs).all()) or bool((errs < 0).any()):
            raise ValueError("Invalid SWR episode priority")
        # Reconcile a local copy. Corrupt priorities must not age or repair
        # the owner's persistent ledger before validation completes.
        if len(self.episode_epochs) != n_ep and not isinstance(self.episode_epochs, list):
            raise ValueError("Invalid SWR epoch ledger")
        epochs = list(self.episode_epochs[:n_ep]) + [0] * max(0, n_ep - len(self.episode_epochs))
        old_mask = torch.tensor([1.0 if ep >= 1 else 0.0 for ep in epochs])
        fresh_mask = 1.0 - old_mask
        # Чередуем (Interleaved Replay): на чётных вызовах приоритезируем новые эпизоды,
        # на нечётных — старые консолидированные эпизоды (если они есть)!
        interleaved = bool((old_mask > 0).any()) and bool((fresh_mask > 0).any())
        if interleaved:
            use_old = (self.interleaved_replays % 2 == 1)
            mask_sel = old_mask if use_old else fresh_mask
            weighted_errs = (errs + 1e-6) * (0.15 + 0.85 * mask_sel)
        else:
            weighted_errs = errs + 1e-6
        total_priority = weighted_errs.sum()
        if not bool(torch.isfinite(total_priority)) or not bool(total_priority > 0):
            raise ValueError("Invalid SWR total episode priority")
        probs = weighted_errs / total_priority
        if type(self.cfg.n_replay_batch) is not int or self.cfg.n_replay_batch < 0:
            raise ValueError("Invalid SWR replay batch size")
        k = min(self.cfg.n_replay_batch, n_ep)
        return populations, errs, epochs, interleaved, probs, k

    def swr_replay(self, cortical_write=None, learn: bool = True,
                   direction: str = "auto", language_replay_write=None, *,
                   transition_policy: str = "legacy", transition_report=None) -> List[int]:
        """P4: Траекторный приоритетный SWR-реплей с Интерливингом старых и новых воспоминаний
        (Foster & Wilson 2006; Buzsáki 2015; McClelland, McNaughton & O'Reilly 1995).

        Чередует проигрывание новых эпизодов бодрствования (epoch == 0) и старых
        консолидированных эпизодов (epoch >= 1), предотвращая катастрофическое забывание."""
        _check_swr_policy(transition_policy, transition_report)
        if direction not in ("auto", "forward", "reverse"):
            raise ValueError("Invalid SWR replay direction")
        if not isinstance(learn, bool):
            raise TypeError("SWR learn flag must be bool")
        if not self.episodes:
            if transition_report is not None:
                transition_report.update(policy=transition_policy, eligible=0, accepted=0, skipped=0)
            return []
        return self._execute_prepared_swr(
            self._prepare_swr_replay(learn), cortical_write, learn, direction,
            language_replay_write, transition_policy, transition_report)

    def _execute_prepared_swr(self, prepared, cortical_write, learn, direction,
                              language_replay_write, transition_policy, transition_report) -> List[int]:
        eligible = accepted = 0
        populations, errs, epochs, interleaved, probs, k = prepared
        n_ep = len(self.episodes)
        if transition_report is not None:
            transition_report.update(policy=transition_policy, eligible=0, accepted=0, skipped=0)
        from ziwago.research.cam_chronological_replay import replay_selection_if_scoped, replay_window_if_scoped
        cam_selection = replay_selection_if_scoped(self, probs, errs, k, direction, learn, transition_policy)
        seed_idx = int(torch.multinomial(probs if cam_selection is None else cam_selection[0], 1, generator=self._rng).item())
        if len(self.episode_epochs) != len(epochs):
            self.episode_epochs[:] = epochs
        if interleaved:
            self.interleaved_replays += 1

        cam_window = replay_window_if_scoped(self, cam_selection, seed_idx, probs)
        step_dir, idx = (_swr_window(seed_idx, k, n_ep, direction, errs)
                         if cam_window is None else cam_window)

        self._dbg_replayed = list(idx)
        self._last_replay_dir = "reverse" if step_dir == -1 else "forward"
        prev_ca3_rep: Optional[torch.Tensor] = None
        prev_chronology = None
        captures = ([_episode_chronology(e) for e in self.episodes]
                    if transition_policy == "provenance_only" else None)
        counts = Counter(_chronology_key(c) for c in captures if c is not None) if captures is not None else None
        conflicts = _chronology_conflicts(captures) if captures is not None else None
        # A callback may insert/evict/reorder episodes or alter a CA3 tensor.
        # Pin selected identities before *either* replay policy calls a writer.
        # Selection, decay and accepted-transition policy remain unchanged.
        must_pin = (captures is not None or (learn and
                    (callable(cortical_write) or callable(language_replay_write))))
        pinned = ({i: (self.episodes[i], (populations[i] if populations is not None
                                        else self.episodes[i][2]).detach().clone())
                   for i in idx} if must_pin else None)
        for step_num, i in enumerate(idx):
            episode = pinned[i][0] if pinned is not None else self.episodes[i]
            ec, dg, ca3, err, unc = episode[:5]
            if pinned is not None:
                ca3 = pinned[i][1]
            elif ca3.ndim == 1:
                ca3 = ca3.unsqueeze(0)
            # Затухающий вдоль траектории коэффициент TD-консолидации
            td_decay = 0.88 ** step_num
            # A read-only replay may select/report a trajectory and advance
            # its replay observation ledger, but cannot invoke write hooks.
            if learn and callable(cortical_write):
                cortical_write(ec, err * td_decay)
            if (learn and callable(language_replay_write) and len(episode) > 5
                    and valid_language_replay_payload(episode[5])):
                language_replay_write(episode[5], err * td_decay)
            current_chronology = captures[i] if captures is not None else None
            if learn and prev_ca3_rep is not None:
                eligible += 1
            proven = (transition_policy == "legacy" or _provenance_adjacent(
                prev_chronology, current_chronology, step_dir, counts, conflicts))
            if learn and prev_ca3_rep is not None and proven:
                accepted += 1
                c1 = ca3.mean(0)
                c0 = prev_ca3_rep.mean(0)
                # При обратном реплее c0 — более поздний шаг, c1 — более ранний
                post_c, pre_c = (c0, c1) if step_dir == -1 else (c1, c0)
                dw_rep = torch.outer(post_c, pre_c) / max(1.0, float(post_c.sum().item()))
                dw_rep.fill_diagonal_(0.0)
                self.w_ca3_seq = (self.w_ca3_seq + 0.03 * dw_rep).clamp(-1.0, 1.0)
            prev_ca3_rep = ca3
            prev_chronology = current_chronology
        if transition_report is not None:
            transition_report.update(eligible=eligible, accepted=accepted, skipped=eligible-accepted)
        return idx

    # ------------------------------------------------------------------
    def sleep_cycle(self, cortical_write=None, *, adenosine: float = 0.0,
                    ach: float = 0.2, rem: bool = True,
                    cortical_bridge_fn=None,
                    swr_adenosine_threshold: float = SWR_ADENOSINE_THRESHOLD,
                    swr_ach_max: float = SWR_ACH_MAX,
                    direction: str = "auto",
                    language_replay_write=None,
                    transition_policy: str = "legacy", transition_report=None) -> Dict[str, object]:
        """Единая точка врезки сна для этого модуля (SWS → SWR → REM).

        Зачем: `swr_replay` и `rem_recombine` были полноценными механизмами, но
        не вызывались НИ ИЗ ОДНОГО цикла сна, а аденозин в `step` не использовался.
        Здесь гейт явный и он же отчитывается в телеметрии:
          1. SWR запускается только при adenosine ≥ swr_adenosine_threshold,
             НИЗКОМ ACh (≤ swr_ach_max: SWR — состояние SWS, а не активного
             бодрствования, Hasselmo 2002) И наличии cortical_write либо
             языкового replay-писателя с размеченными языковыми эпизодами;
          2. REM-рекомбинация — только если `rem=True` и эпизодов ≥ 2.
        Куда вызвать снаружи (чужая зона): в `organism_core._on_sleep_phase` на
        переходе nrem→rem и в `sleep_cycle()` — `hippo.sleep_cycle(cortical_write,
        adenosine=float(core.chemistry.s.ado), ach=bundle["ach"], rem=True)`.
        """
        _check_swr_policy(transition_policy, transition_report)
        if direction not in ("auto", "forward", "reverse"):
            raise ValueError("Invalid SWR replay direction")
        adenosine = _finite_sleep_scalar(adenosine, "adenosine")
        ach = _finite_sleep_scalar(ach, "ACh")
        swr_adenosine_threshold = _finite_sleep_scalar(swr_adenosine_threshold, "SWR adenosine threshold")
        swr_ach_max = _finite_sleep_scalar(swr_ach_max, "SWR ACh threshold")
        if ach < 0 or not 0 <= swr_adenosine_threshold <= 1 or swr_ach_max < 0:
            raise ValueError("Invalid SWR gate inputs")
        ado = float(max(0.0, min(1.0, adenosine)))
        n_ep = len(self.episodes)
        ado_ok = bool(ado >= float(swr_adenosine_threshold))
        ach_ok = bool(float(ach) <= float(swr_ach_max))
        language_target_count = sum(len(ep) > 5 and valid_language_replay_payload(ep[5])
                                    for ep in self.episodes)
        language_targets = language_target_count > 0
        cortical_write_connected = callable(cortical_write)
        language_write_connected = callable(language_replay_write) and language_targets
        replay_bridge_connected = cortical_write_connected or language_write_connected
        gate_open = bool(ado_ok and ach_ok and n_ep > 0 and replay_bridge_connected)
        if rem:
            if cortical_bridge_fn is not None and not callable(cortical_bridge_fn):
                raise TypeError("REM cortical bridge must be callable")
            self._validate_rem_bank()
        prepared_swr = self._prepare_swr_replay(True) if gate_open else None
        # A known malformed later phase must not be discovered after our
        # earlier phase already called arbitrary cortical write hooks. This
        # is input preflight, not rollback of externally failing callbacks.
        if transition_report is not None:
            transition_report.update(policy=transition_policy, eligible=0, accepted=0, skipped=0)
        self.adenosine = ado
        skipped_reason = None
        replayed: List[int] = []
        if n_ep <= 0:
            skipped_reason = "no_episodes"
        elif not ado_ok:
            skipped_reason = "adenosine_below_threshold"
        elif not ach_ok:
            skipped_reason = "ach_above_threshold"
        elif not replay_bridge_connected:
            skipped_reason = ("no_language_replay_targets" if callable(language_replay_write)
                              else "no_cortical_write")
        else:
            if getattr(self.swr_replay, "__func__", None) is Hippocampus.swr_replay:
                replayed = self._execute_prepared_swr(
                    prepared_swr, cortical_write, True, direction,
                    language_replay_write, transition_policy, transition_report)
            else:
                # Preserve extension hooks; they still get the bank preflight.
                replayed = self.swr_replay(
                    cortical_write, learn=True, direction=direction,
                    language_replay_write=language_replay_write,
                    transition_policy=transition_policy, transition_report=transition_report)
        rem_out: Dict[str, float] = {}
        rem_reason = None
        if not rem:
            rem_reason = "not_requested"
        elif n_ep == 0:
            rem_reason = "no_episodes"
        else:
            # rem_recombine() also performs cohort aging when there is only one
            # episode; the production sleep wrapper must not bypass that work.
            # A preceding SWR writer could have changed the bank, so only
            # reuse the initial preflight when no such writer was invoked.
            rem_out = (self.rem_recombine(cortical_bridge_fn=cortical_bridge_fn)
                       if gate_open or getattr(self.rem_recombine, "__func__", None) is not Hippocampus.rem_recombine
                       else self._rem_recombine_validated(cortical_bridge_fn))
        self.sleep_cycles += 1
        return {
            "sleep_cycle": int(self.sleep_cycles),
            "adenosine": round(ado, 4),
            "adenosine_threshold": round(float(swr_adenosine_threshold), 4),
            "adenosine_gate_open": ado_ok,
            "ach": round(float(ach), 4),
            "ach_max": round(float(swr_ach_max), 4),
            "ach_gate_open": ach_ok,
            "episodes": int(n_ep),
            "swr_gate_open": gate_open,
            "swr_cortical_write_connected": cortical_write_connected,
            "swr_language_replay_connected": language_write_connected,
            "swr_language_target_episodes": language_target_count,
            "swr_skipped_reason": skipped_reason,
            "replayed": list(replayed),
            "replay_direction": getattr(self, "_last_replay_dir", None),
            "rem": rem_out,
            "rem_skipped_reason": rem_reason,
        }


class CompositionalThetaGammaIndexer:
    """D4 (archnext.txt): Композиционный Тета-Гамма Индексатор Паттернов (Product-Quantized
    Role × Filler MTL/CA3 Memory, Buzsáki 2010; Kanerva 2009).

    Решает проблему «Предела детских историй» (насыщение плоской памяти после ~10k паттернов):
      - Плоская память из K = 256 клеток хранит только O(K) неделимых эпизодов.
      - Факторизованная память делит вектор эпизода на M = 4 тета-гамма ролевых слота
        (Subject × Verb × Object × Context), где каждый слот имеет K_sub = 64 прототипа.
      - Суммарное число прототипов равно 4 × 64 = 256 (та же память!), но комбинаторная
        ёмкость ортогональных связок составляет 64^4 = 16 777 216 (16.7M!) уникальных паттернов!
    """

    def __init__(self, n_slots: int = 4, k_per_slot: int = 64, d_slot: int = 16, seed: int = 42):
        self.n_slots = int(n_slots)
        self.k_per_slot = int(k_per_slot)
        self.d_slot = int(d_slot)
        g = torch.Generator().manual_seed(seed)
        self.codebooks = torch.randn(self.n_slots, self.k_per_slot, self.d_slot, generator=g)
        self.codebooks = self.codebooks / self.codebooks.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self.slot_salience = torch.zeros(self.n_slots, self.k_per_slot)
        self.slot_floor = torch.zeros(self.n_slots, self.k_per_slot)
        # Разреженный ассоциативный индекс композиционных кортежей (s0, s1, s2, s3) -> trace strength
        self.compositional_traces: Dict[Tuple[int, ...], float] = {}

    def theoretical_capacity(self) -> int:
        return int(self.k_per_slot ** self.n_slots)

    def encode_and_bind(self, slot_ids: Tuple[int, ...], salience: float = 1.0, learn: bool = True) -> Tuple[int, ...]:
        """Привязывает кортеж ролевых элементов (Subject, Verb, Object, Context) к композиционному следу."""
        quant_tuple = tuple(int(s) % self.k_per_slot for s in slot_ids[: self.n_slots])
        if learn:
            prev_val = self.compositional_traces.get(quant_tuple, 0.0)
            self.compositional_traces[quant_tuple] = min(5.0, prev_val * 0.995 + 0.35 * float(salience))
            for m, k_idx in enumerate(quant_tuple):
                new_s = min(5.0, float(self.slot_salience[m, k_idx].item()) * 0.995 + 0.15 * float(salience))
                self.slot_salience[m, k_idx] = max(float(self.slot_floor[m, k_idx].item()), new_s)
                if new_s > 0.65:
                    self.slot_floor[m, k_idx] = max(float(self.slot_floor[m, k_idx].item()), min(4.6, new_s * 0.88))
        return quant_tuple


class SBCVSAShardedHippocampus:
    """Фаза 2 Глобального Плана v8.0 (snnscience.docx §3.3, Изъян 3):
    Распределённая Хэш-Таблица Гиппокампа на базе Разреженных Блочных Кодов VSA
    (`SBC-VSA Sharded Hippocampal DHT` + `Adaptive Multi-Probe LSH` + `Two-Clock θ/γ Replay`).

    Решает проблему «Узкого места памяти и предела детских историй (~10k тиков)»:
      1. Разреженные Блочные Коды (`Sparse Block-Codes VSA`, D = 1024 = 16 блоков × 64 линии):
         - Вместо круговой свёртки HRR через БПФ (O(D log D), превращающей спайки в плотный шум)
           связывание (Binding ⊗) двух разреженных кодов выполняется как поблочный модульный
           циклический сдвиг индексов: idx(A ⊗ B)_b = (idx(A)_b + idx(B)_b) mod 64 за O(B) = 16
           целочисленных операций со 100% обратимостью без потерь!
      2. 4 функциональных шарда гиппокампа (`K = 4`):
         - Шард 0 (`Dorsal-Spatial`): пространственно-контекстная решётка MEC;
         - Шард 1 (`Ventral-Affective`): эмоциональная валентность BLA и метаболическая ценность;
         - Шард 2 (`Lexical-Semantic`): ролевая структура Subject–Verb–Object;
         - Шард 3 (`Causal-Temporal`): траектория переходов состояний (s_t, a_t) -> s_{t+1}.
         Один логический эпизод индексируется во всех четырёх шардах; поэтому общий
         потолок уникальных эпизодов равен `shard_capacity = 9600`, а не 4 × 9600.
         Поиск внутри каждого модального индекса идёт по выбранным LSH-корзинам.
      3. Адаптивный Multi-Probe LSH по сигналу новизны CA1:
         - При низком `ca1_mismatch` используется `1` пробник на шард (минимальная задержка);
         - При высоком `ca1_mismatch` (новизна/неопределённость) число пробников автоматически
           расширяется до `4` соседних LSH-корзин для ассоциативного достраивания по зашумлённому ключу.
      4. Двухчасовой реплей (`Two-Clock θ/γ Replay`):
         - Быстрые γ-такты (25 мс) выполняют локальное достраивание паттерна внутри каждого шарда;
         - Медленные θ-такты (125 мс, каждый 5-й γ-такт) собирают целостный мультимодальный эпизод
           через развязывание глобального ключа `SBC-VSA`.
    """

    SHARD_NAMES: Tuple[str, ...] = (
        "Dorsal-Spatial",
        "Ventral-Affective",
        "Lexical-Semantic",
        "Causal-Temporal",
    )

    def __init__(
        self,
        n_shards: int = 4,
        n_blocks: int = 16,
        block_len: int = 64,
        shard_capacity: int = 9600,
        n_lsh_buckets: int = 256,
        seed: int = 42,
    ):
        self.n_shards = int(n_shards)
        self.n_blocks = int(n_blocks)
        self.block_len = int(block_len)
        self.shard_capacity = int(shard_capacity)
        if self.shard_capacity < 1:
            raise ValueError("shard_capacity must be positive")
        self.n_lsh_buckets = int(n_lsh_buckets)

        g = torch.Generator().manual_seed(seed)
        # Фиксированные ролевые коды шардов R_0 .. R_{K-1}, каждый длины B = 16 со значениями [0..63]
        self.role_codes: List[Tuple[int, ...]] = [
            tuple(int(x) for x in torch.randint(0, self.block_len, (self.n_blocks,), generator=g).tolist())
            for _ in range(self.n_shards)
        ]

        # 4 независимых шарда DHT: каждый шард содержит LSH-таблицу bucket_id -> список записей (ep_id, code, salience)
        self.shard_buckets: List[Dict[int, List[Tuple[int, Tuple[int, ...], float]]]] = [
            {} for _ in range(self.n_shards)
        ]
        self.shard_counts: List[int] = [0 for _ in range(self.n_shards)]

        # Глобальный реестр композитных VSA-ключей эпизодов: ep_id -> (bound_composite_codes, salience)
        self.episodes_vsa: Dict[int, Tuple[Tuple[Tuple[int, ...], ...], float]] = {}
        # Исходные (до bind) коды каждого шарда: без них нельзя измерить точность
        # реплея — сравнение unbind с самим собой было бы тавтологией.
        self.episode_slot_codes: Dict[int, Tuple[Tuple[int, ...], ...]] = {}
        self.next_ep_id: int = 0
        self.gamma_tick_counter: int = 0
        self.theta_bindings_completed: int = 0

        # --- next9.txt #4: HippoRAG Personalized PageRank (Gutierrez et al. 2024, arxiv 2405.14831) ---
        # Разреженный ассоциативный граф поверх SBC-VSA-DHT для многошаговых цепочек (Concept A -> Concept B -> Concept C)
        self.ppr_adj: Dict[int, Dict[int, float]] = {}
        self._ppr_incoming: Optional[Dict[int, set[int]]] = None
        self.concept_to_episodes: Dict[str, List[int]] = {}
        self.episode_to_concepts: Dict[int, List[str]] = {}
        self.concept_adj: Dict[str, Dict[str, float]] = {}
        self._last_stored_ep_id: Optional[int] = None

    def index_size(self) -> int:
        """Число проиндексированных записей во всех шардах: цена полного свипа."""
        return int(sum(len(bucket) for shard in self.shard_buckets
                       for bucket in shard.values()))

    def total_capacity(self) -> int:
        """Максимум уникальных эпизодов в общем реестре, дублируемом по шардам."""
        return int(self.shard_capacity)

    def capacity_expansion_factor(self, flat_baseline: int = 256) -> float:
        return float(self.total_capacity()) / float(max(1, flat_baseline))

    def bind(self, code_a: Tuple[int, ...], code_b: Tuple[int, ...]) -> Tuple[int, ...]:
        """Поблочное модульное связывание SBC-VSA за O(B) целочисленных сложений (без FFT)."""
        return tuple((int(a) + int(b)) % self.block_len for a, b in zip(code_a, code_b))

    def unbind(self, bound_code: Tuple[int, ...], role_code: Tuple[int, ...]) -> Tuple[int, ...]:
        """Точное обратимое развязывание SBC-VSA за O(B): unbind(bind(A, R), R) == A."""
        return tuple((int(c) - int(r)) % self.block_len for c, r in zip(bound_code, role_code))

    def block_similarity(self, code_a: Tuple[int, ...], code_b: Tuple[int, ...],
                         *, sparse_activity: bool = False) -> float:
        """Compare block codes, excluding shared inactivity for sparse DG cues."""
        if sparse_activity:
            zero_quant = int(round(0.5 * (self.block_len - 1)))
            inactive = tuple((zero_quant + block * 3) % self.block_len
                             for block in range(self.n_blocks))
            active_a = {i for i, value in enumerate(code_a[:self.n_blocks])
                        if int(value) != inactive[i]}
            active_b = {i for i, value in enumerate(code_b[:self.n_blocks])
                        if int(value) != inactive[i]}
            union = active_a | active_b
            return float(len(active_a & active_b)) / float(len(union)) if union else 0.0
        matches = sum(1 for a, b in zip(code_a, code_b) if int(a) == int(b))
        return float(matches) / float(max(1, self.n_blocks))

    def _lsh_bucket(self, code: Tuple[int, ...], probe_offset: int = 0) -> int:
        """Консистентный LSH-хэш по первым 4 блокам разреженного кода с поддержкой смещения пробника."""
        h = (code[0] * 131 + code[1] * 37 + code[2] * 7 + code[3] + probe_offset) % self.n_lsh_buckets
        return int(h)

    def adaptive_num_probes(self, ca1_mismatch: float) -> int:
        """Адаптивно выбирает число LSH-пробников (от 1 до 4) пропорционально сигналу новизны CA1."""
        m = max(0.0, _finite_sleep_scalar(ca1_mismatch, "DHT mismatch"))
        if m < 0.15:
            return 1
        if m < 0.35:
            return 2
        if m < 0.65:
            return 3
        return 4

    def vector_to_block_code(self, vec: torch.Tensor, shard_idx: int = 0) -> Tuple[int, ...]:
        """Преобразует произвольный тензор активности в разреженный блочный код длины B = 16."""
        flat = vec.detach().flatten().float()
        if flat.numel() == 0:
            return tuple(0 for _ in range(self.n_blocks))
        n = flat.numel()
        # Preserve the existing DHT addresses and Python rounding. Gather once
        # to avoid a device synchronization for every block.
        indices = (torch.arange(self.n_blocks, device=flat.device) * 17 + shard_idx * 13) % n
        values = flat.index_select(0, indices).tolist()
        return self._quantize_block_values(values)

    def _quantize_block_values(self, values) -> Tuple[int, ...]:
        codes: List[int] = []
        for b, val in enumerate(values):
            quant = int(round((math.tanh(val) + 1.0) * 0.5 * (self.block_len - 1))) % self.block_len
            codes.append((quant + b * 3) % self.block_len)
        return tuple(codes)

    def vector_to_block_codes(self, requests) -> List[Tuple[int, ...]]:
        """Exactly the original scalar quantizer, batching sampled device reads.

        Each item is (vector, shard_idx). Index arithmetic, FP32 conversion,
        tanh and Python rounding are unchanged; no projection/basis or RNG
        introduction. Accelerators transfer sampled values once per device.
        """
        requests = list(requests)
        if getattr(self.vector_to_block_code, "__func__", None) is not SBCVSAShardedHippocampus.vector_to_block_code:
            return [self.vector_to_block_code(v, shard_idx=s) for v,s in requests]
        results = [None] * len(requests)
        pending = {}
        index_cache = {}
        for position, (vec, shard_idx) in enumerate(requests):
            flat = vec.detach().flatten().float()
            n = flat.numel()
            if n == 0:
                results[position] = (0,) * self.n_blocks
                continue
            key = flat.device, n, shard_idx
            indices = index_cache.get(key)
            if indices is None:
                indices = (torch.arange(self.n_blocks, device=flat.device) * 17 + shard_idx * 13) % n
                index_cache[key] = indices
            sampled = flat.index_select(0, indices)
            if flat.device.type == "cpu":
                results[position] = self._quantize_block_values(sampled.tolist())
            else:
                pending.setdefault(flat.device, []).append((position, sampled))
        for group in pending.values():
            rows = torch.stack([row for _,row in group]).tolist()
            for (position,_), values in zip(group,rows):
                results[position] = self._quantize_block_values(values)
        return results

    def _validate_next_episode_id(self) -> None:
        # A stale allocator in a legacy/corrupt snapshot must not overwrite a
        # living address (or silently reuse an earlier ID after eviction).
        # Check before eviction and before the enclosing replay-buffer append.
        from ..research.cam_dht_write_index import allocator_if_scoped
        if allocator_if_scoped(self):
            return
        nxt = self.next_ep_id
        if (type(nxt) is not int or nxt < 0
                or (self.episodes_vsa and nxt <= max(self.episodes_vsa))
                or (self._last_stored_ep_id is not None and nxt <= self._last_stored_ep_id)):
            raise ValueError("DHT episode allocator is not ahead of stored identity")

    def _current_bucket_entry(self, shard_idx, ep_id, code, salience) -> bool:
        """Reject orphan/stale memberships using the live registry identity.

        Source addresses may be absent from older snapshots: without that
        receipt do not infer a new address. The live salience still has to
        agree. A stale record must not suppress a later genuine membership.
        """
        live = self.episodes_vsa.get(ep_id)
        if live is None or live[1] != salience:
            return False
        source = getattr(self, "episode_slot_codes", {}).get(ep_id)
        return not source or tuple(code) == tuple(source[shard_idx % len(source)])

    def _validate_episode_write(self, slot_codes, salience, ca1_mismatch, concepts):
        # Validate all supplied addresses and metadata before the first eviction,
        # counter increment, or bucket write. Keep the existing modality cycling
        # contract; even unused codes are persisted in episode_slot_codes.
        if (not 1 <= self.n_shards <= len(self.SHARD_NAMES) or self.n_blocks < 8 or self.block_len < 1
                or self.n_lsh_buckets < 1 or not isinstance(slot_codes, (list, tuple))
                or not slot_codes):
            raise ValueError("Invalid DHT slot geometry")
        try:
            if any(not isinstance(code, (list, tuple)) or len(code) != self.n_blocks
                   or any(isinstance(v, bool) for v in code) for code in slot_codes):
                raise ValueError("Invalid DHT slot width")
            normalized_codes = [tuple(operator.index(v) for v in code) for code in slot_codes]
            if any(not 0 <= v < self.block_len for code in normalized_codes for v in code):
                raise ValueError("Invalid DHT block index")
            salience, ca1_mismatch = float(salience), float(ca1_mismatch)
            if not math.isfinite(salience) or not math.isfinite(ca1_mismatch):
                raise ValueError("Non-finite DHT salience or mismatch")
            if concepts is not None and (not isinstance(concepts, (list, tuple))
                                         or any(not isinstance(c, str) for c in concepts)):
                raise ValueError("Invalid DHT concepts")
        except (TypeError, OverflowError) as exc:
            raise ValueError("Invalid DHT episode metadata") from exc
        self._validate_next_episode_id()
        return normalized_codes, salience, ca1_mismatch

    def store_composite_episode(
        self,
        slot_codes: List[Tuple[int, ...]],
        salience: float = 1.0,
        ca1_mismatch: float = 0.1,
        concepts: Optional[List[str]] = None,
    ) -> int:
        """Записывает мультимодальный эпизод параллельно в 4 шарда DHT с ролевым связыванием SBC-VSA
        и автоматически обновляет ассоциативный граф HippoRAG PPR (arxiv 2405.14831)."""
        slot_codes, salience, ca1_mismatch = self._validate_episode_write(
            slot_codes, salience, ca1_mismatch, concepts)
        while len(self.episodes_vsa) > self.shard_capacity:
            self._evict_episode(min(self.episodes_vsa))
        if len(self.episodes_vsa) == self.shard_capacity:
            oldest_id = self.next_ep_id - self.shard_capacity
            self._evict_episode(
                oldest_id if oldest_id in self.episodes_vsa else min(self.episodes_vsa))
        ep_id = self.next_ep_id
        self.next_ep_id += 1
        bound_tuple_list: List[Tuple[int, ...]] = []
        neighbor_weights: Dict[int, float] = {}
        for s_idx in range(self.n_shards):
            filler_code = slot_codes[s_idx % len(slot_codes)]
            bound_code = self.bind(filler_code, self.role_codes[s_idx])
            bound_tuple_list.append(bound_code)
            b_id = self._lsh_bucket(filler_code, probe_offset=0)
            bucket = self.shard_buckets[s_idx].setdefault(b_id, [])
            # Связываем с близкими эпизодами в той же LSH-корзине для графа HippoRAG PPR
            for prev_ep, prev_code, prev_sal in bucket[-8:]:
                if prev_ep != ep_id and self._current_bucket_entry(s_idx, prev_ep, prev_code, prev_sal):
                    sim = self.block_similarity(
                        filler_code, prev_code, sparse_activity=(s_idx == 1))
                    if sim >= 0.25:
                        neighbor_weights[prev_ep] = max(neighbor_weights.get(prev_ep, 0.0), sim)
            bucket.append((ep_id, filler_code, float(salience)))
            self.shard_counts[s_idx] += 1
            # Также индексируем во вторичную LSH-корзину по второй четвёрке блоков для устойчивости к шуму
            b_id2 = (filler_code[4] * 131 + filler_code[5] * 37 + filler_code[6] * 7 + filler_code[7]) % self.n_lsh_buckets
            if b_id2 != b_id:
                self.shard_buckets[s_idx].setdefault(int(b_id2), []).append((ep_id, filler_code, float(salience)))

        self.episodes_vsa[ep_id] = (tuple(bound_tuple_list), float(salience))
        self.episode_slot_codes[ep_id] = tuple(
            tuple(int(x) for x in code) for code in slot_codes)
        self.ppr_adj.setdefault(ep_id, {})

        # Legacy insertion-order association; scoped experiments can require
        # actual witnessed lineage/tick adjacency instead of storage order.
        from ..research.cam_dht_chronology import dht_temporal_predecessor_if_scoped, finish_dht_store_if_scoped
        temporal_predecessor = dht_temporal_predecessor_if_scoped(self, ep_id, self._last_stored_ep_id)
        if (temporal_predecessor in self.episodes_vsa and temporal_predecessor != ep_id):
            self.link_episodes(temporal_predecessor, ep_id, weight=0.45)
        self._last_stored_ep_id = ep_id

        for nb_ep, w_sim in neighbor_weights.items():
            self.link_episodes(ep_id, nb_ep, weight=float(w_sim))

        if concepts:
            self.episode_to_concepts[ep_id] = list(concepts)
            for c_name in concepts:
                ep_list = self.concept_to_episodes.setdefault(c_name, [])
                for existing_ep in ep_list[-8:]:
                    if existing_ep != ep_id and existing_ep in self.episodes_vsa:
                        self.link_episodes(existing_ep, ep_id, weight=0.85)
                ep_list.append(ep_id)
            for i in range(len(concepts) - 1):
                self.bind_concept_edge(concepts[i], concepts[i + 1], weight=0.90)

        finish_dht_store_if_scoped(self, ep_id, neighbor_weights, concepts)
        return ep_id

    def _evict_episode(self, ep_id: int) -> None:
        slot_codes = self.episode_slot_codes.pop(ep_id, None)
        self.episodes_vsa.pop(ep_id, None)
        if slot_codes:
            for shard_idx, shard in enumerate(self.shard_buckets):
                removed_from_shard = False
                filler_code = slot_codes[shard_idx % len(slot_codes)]
                bucket_ids = {
                    self._lsh_bucket(filler_code),
                    (filler_code[4] * 131 + filler_code[5] * 37
                     + filler_code[6] * 7 + filler_code[7]) % self.n_lsh_buckets,
                }
                for bucket_id in bucket_ids:
                    bucket = shard.get(bucket_id)
                    if bucket is None:
                        continue
                    remaining = [entry for entry in bucket if entry[0] != ep_id]
                    removed_from_shard |= len(remaining) != len(bucket)
                    if remaining:
                        shard[bucket_id] = remaining
                    else:
                        del shard[bucket_id]
                if removed_from_shard:
                    self.shard_counts[shard_idx] = max(0, self.shard_counts[shard_idx] - 1)
        else:
            for shard_idx, shard in enumerate(self.shard_buckets):
                removed_from_shard = False
                for bucket_id, bucket in list(shard.items()):
                    remaining = [entry for entry in bucket if entry[0] != ep_id]
                    removed_from_shard |= len(remaining) != len(bucket)
                    if remaining:
                        shard[bucket_id] = remaining
                    else:
                        del shard[bucket_id]
                if removed_from_shard:
                    self.shard_counts[shard_idx] = max(0, self.shard_counts[shard_idx] - 1)
        incoming = self._ensure_ppr_incoming()
        for source_id in incoming.pop(ep_id, set()):
            self.ppr_adj.get(source_id, {}).pop(ep_id, None)
        neighbors = self.ppr_adj.pop(ep_id, {})
        for neighbor_id in neighbors:
            incoming.get(neighbor_id, set()).discard(ep_id)
        from ..research.cam_dht_write_index import evict_postings_if_scoped
        if not evict_postings_if_scoped(self, ep_id):
            self.episode_to_concepts.pop(ep_id, None)
            for concept, episode_ids in list(self.concept_to_episodes.items()):
                remaining_ids = [item for item in episode_ids if item != ep_id]
                if remaining_ids:
                    self.concept_to_episodes[concept] = remaining_ids
                else:
                    del self.concept_to_episodes[concept]
        if self._last_stored_ep_id == ep_id:
            self._last_stored_ep_id = None

    def link_episodes(self, ep_a: int, ep_b: int, weight: float = 0.5, bidirectional: bool = True) -> None:
        """Добавляет взвешенное ассоциативное ребро между двумя эпизодами в графе HippoRAG."""
        ep_a, ep_b = _dht_episode_identity(ep_a), _dht_episode_identity(ep_b)
        if ep_a not in self.episodes_vsa or ep_b not in self.episodes_vsa:
            raise ValueError("DHT graph edge requires two stored episode IDs")
        w = max(0.01, _finite_sleep_scalar(weight, "DHT edge weight"))
        if ep_a == ep_b:
            return
        incoming = self._ensure_ppr_incoming()
        adj_a = self.ppr_adj.setdefault(int(ep_a), {})
        adj_a[int(ep_b)] = max(adj_a.get(int(ep_b), 0.0), w)
        incoming.setdefault(int(ep_b), set()).add(int(ep_a))
        if bidirectional:
            adj_b = self.ppr_adj.setdefault(int(ep_b), {})
            adj_b[int(ep_a)] = max(adj_b.get(int(ep_a), 0.0), w * 0.85)
            incoming.setdefault(int(ep_a), set()).add(int(ep_b))

    def _ensure_ppr_incoming(self) -> Dict[int, set[int]]:
        incoming = getattr(self, "_ppr_incoming", None)
        if incoming is None:
            incoming = {}
            for source_id, neighbors in self.ppr_adj.items():
                for target_id in neighbors:
                    incoming.setdefault(target_id, set()).add(source_id)
            self._ppr_incoming = incoming
        return incoming

    def bind_concept_edge(self, concept_a: str, concept_b: str, weight: float = 0.85) -> None:
        """Связывает два концепта (Concept A -> Concept B) в графе знаний HippoRAG и сшивает их эпизоды."""
        if concept_a == concept_b:
            return
        w = max(0.05, _finite_sleep_scalar(weight, "DHT concept edge weight"))
        ca = self.concept_adj.setdefault(concept_a, {})
        ca[concept_b] = max(ca.get(concept_b, 0.0), w)
        cb = self.concept_adj.setdefault(concept_b, {})
        cb[concept_a] = max(cb.get(concept_a, 0.0), w * 0.8)
        for ep_a in self.concept_to_episodes.get(concept_a, ())[-4:]:
            for ep_b in self.concept_to_episodes.get(concept_b, ())[-4:]:
                if ep_a in self.episodes_vsa and ep_b in self.episodes_vsa:
                    self.link_episodes(ep_a, ep_b, weight=w)

    @staticmethod
    def _ppr_weight_normalization(ordered):
        total = sum(weight for _, weight in ordered)
        if math.isfinite(total):
            return ordered, total
        # The public graph admits finite positive edge weights. A finite
        # vector can still overflow its sum; divide by max before summing
        # only in that case, preserving ordinary floating-point results.
        if not ordered or any(not math.isfinite(w) or w <= 0.0 for _, w in ordered):
            raise ValueError("Invalid PPR edge weights")
        scale = max(w for _, w in ordered)
        scaled = [(v, w / scale) for v, w in ordered]
        return scaled, sum(w for _, w in scaled)

    def _ppr_normalized_neighbors(self, ordered):
        """Query-local transition ratios, preserving exact scalar division."""
        neighbors, total = self._ppr_weight_normalization(ordered)
        denominator = max(1e-6, total)
        return [(v, weight / denominator) for v, weight in neighbors]

    def ppr_associative_recall(
        self,
        seed_episode_ids: Optional[List[int]] = None,
        seed_concepts: Optional[List[str]] = None,
        query_slot_codes: Optional[List[Tuple[int, ...]]] = None,
        damping: float = 0.85,
        max_iters: int = 15,
        top_k: int = 5,
        *,
        _query_retrieval: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """HippoRAG Personalized PageRank (Gutierrez et al. 2024, arxiv 2405.14831; next9.txt #4):
        Выполняет многошаговое распространение активации с перезапуском (Personalized PageRank):
            p^{(t+1)} = (1 - α) · p_0 + α · M^T p^{(t)}
        поверх шардированной памяти SBC-VSA-DHT и графа концептов, позволяя находить
        многошаговые ассоциативные цепочки вида Concept A -> Concept B -> Concept C,
        даже если A и C никогда не встречались в одном эпизоде напрямую!"""
        # 1. Формируем вектор персонализации (телепортации) p_0 по эпизодам и концептам
        from ..research.cam_dht_version import dht_eligible_if_scoped, record_dht_graph_if_scoped
        cam_allowed = dht_eligible_if_scoped(self)
        from ..research.cam_dht_successor import temporal_dht_query_if_scoped, temporal_neighbors_if_scoped, finish_temporal_query_if_scoped
        cam_temporal = temporal_dht_query_if_scoped(self)
        p0_ep: Dict[int, float] = {}
        if seed_episode_ids:
            for raw_id in seed_episode_ids:
                eid = _dht_episode_identity(raw_id)
                if eid in self.episodes_vsa and (cam_allowed is None or eid in cam_allowed):
                    p0_ep[eid] = p0_ep.get(eid, 0.0) + 1.0
        if seed_concepts:
            for cname in seed_concepts:
                for raw_id in self.concept_to_episodes.get(cname, ()):
                    eid = _dht_episode_identity(raw_id)
                    if eid in self.episodes_vsa and (cam_allowed is None or eid in cam_allowed):
                        p0_ep[eid] = p0_ep.get(eid, 0.0) + 1.0
        if not p0_ep and query_slot_codes is not None:
            init_ret = (_query_retrieval if _query_retrieval is not None else
                        self.retrieve_multiprobe(query_slot_codes, ca1_mismatch=0.35, top_k=3))
            for raw_id, sc in zip(init_ret["top_episode_ids"][:3], init_ret["top_scores"][:3]):
                eid = _dht_episode_identity(raw_id)
                if eid in self.episodes_vsa and (cam_allowed is None or eid in cam_allowed):
                    p0_ep[eid] = max(0.1, _finite_sleep_scalar(sc, "PPR query score"))

        total_p0 = sum(p0_ep[k] for k in sorted(p0_ep))
        if total_p0 <= 0.0:
            record_dht_graph_if_scoped(self, (), (), (), ())
            finish_temporal_query_if_scoped(self, cam_temporal, (), (), ())
            return {
                "ranked_episode_ids": [],
                "ranked_scores": [],
                "concept_chain": [],
                "multi_hop_chain_ids": [],
                "iterations": 0,
                "status": "no_seed",
            }
        p0_ep = {k: p0_ep[k] / total_p0 for k in sorted(p0_ep)}

        # 2. Итерации Personalized PageRank по графу эпизодов ppr_adj
        alpha = max(0.05, min(0.95, _finite_sleep_scalar(damping, "PPR damping")))
        n_iters = max(1, int(max_iters))
        p_curr: Dict[int, float] = dict(p0_ep)
        parent_map: Dict[int, int] = {k: k for k in p0_ep}
        # Session-local canonical adjacency; the graph is read-only throughout
        # recall, so no persistent index or invalidation contract is needed.
        from ..research.cam_dht_batch_similarity import csr_propagate_if_scoped
        cam_csr=csr_propagate_if_scoped(self,p0_ep,alpha,n_iters,cam_allowed,cam_temporal,kind="episode")
        if cam_csr is not None:
            p_curr,parent_map=cam_csr
        else:
            from ..research.cam_compiled_ppr import compiled_neighbors_if_scoped
            cam_neighbors = compiled_neighbors_if_scoped(self, cam_allowed, cam_temporal)
            from ..research.cam_dht_batch_similarity import ppr_cache_if_scoped, record_ppr_rows_if_scoped
            if cam_neighbors is None:
                cam_neighbors = ppr_cache_if_scoped(self,cam_allowed,cam_temporal,kind="episode")
            canonical_neighbors = {} if cam_neighbors is None else cam_neighbors
            cam_episode_before=len(canonical_neighbors)

            for _ in range(n_iters):
                p_next: Dict[int, float] = {k: (1.0 - alpha) * v for k, v in p0_ep.items()}
                for u, pu in sorted(p_curr.items()):
                    if pu < 1e-6:
                        continue
                    if u not in canonical_neighbors:
                        ordered = sorted((v, w) for v, w in self.ppr_adj.get(u, {}).items()
                                         if v in self.episodes_vsa and (cam_allowed is None or v in cam_allowed))
                        native_neighbors = self._ppr_normalized_neighbors(ordered)
                        canonical_neighbors[u] = temporal_neighbors_if_scoped(self, cam_temporal, u, native_neighbors, cam_allowed)
                    nbrs = canonical_neighbors[u]
                    source_flow = alpha * pu
                    if not nbrs:
                        p_next[u] = p_next.get(u, 0.0) + source_flow
                        continue
                    for v, ratio in nbrs:
                        flow = source_flow * ratio
                        p_next[v] = p_next.get(v, 0.0) + flow
                        if v not in parent_map and u in parent_map:
                            parent_map[v] = u
                p_curr = p_next

            record_ppr_rows_if_scoped(self,"episode",cam_episode_before,len(canonical_neighbors))
        ranked_eps = heapq.nsmallest(max(1, int(top_k)), p_curr.items(),
                                     key=lambda kv: (-kv[1], kv[0]))

        # 3. Персонализированный PageRank по графу концептов для построения явной цепочки Concept A -> Concept B -> Concept C
        concept_chain: List[str] = []
        if self.concept_adj and cam_allowed is None and (cam_temporal is None or cam_temporal["mix"]==0.):
            c_seeds = list(seed_concepts) if seed_concepts else []
            if not c_seeds:
                for eid in p0_ep:
                    c_seeds.extend(self.episode_to_concepts.get(eid, []))
            if c_seeds:
                c_p0 = {c: 1.0 / len(c_seeds) for c in c_seeds}
                c_curr = dict(c_p0)
                c_parent: Dict[str, str] = {c: c for c in c_seeds}
                cam_concept_csr=csr_propagate_if_scoped(self,c_p0,alpha,n_iters,cam_allowed,cam_temporal,kind="concept")
                if cam_concept_csr is not None:
                    c_curr,c_parent=cam_concept_csr
                else:
                    from ..research.cam_compiled_ppr import compiled_concept_neighbors_if_scoped
                    cam_concept_neighbors = compiled_concept_neighbors_if_scoped(self)
                    if cam_concept_neighbors is None:
                        cam_concept_neighbors=ppr_cache_if_scoped(self,cam_allowed,cam_temporal,kind="concept")
                    canonical_concept_neighbors = {} if cam_concept_neighbors is None else cam_concept_neighbors
                    cam_concept_before=len(canonical_concept_neighbors)
                    for _ in range(n_iters):
                        c_next: Dict[str, float] = {c: (1.0 - alpha) * v for c, v in c_p0.items()}
                        for cu, p_cu in sorted(c_curr.items()):
                            if cu not in canonical_concept_neighbors:
                                ordered = sorted(self.concept_adj.get(cu, {}).items())
                                canonical_concept_neighbors[cu] = self._ppr_normalized_neighbors(ordered)
                            cnbrs = canonical_concept_neighbors[cu]
                            source_flow = alpha * p_cu
                            if not cnbrs:
                                c_next[cu] = c_next.get(cu, 0.0) + source_flow
                                continue
                            for cv, ratio in cnbrs:
                                c_next[cv] = c_next.get(cv, 0.0) + source_flow * ratio
                                if cv not in c_parent:
                                    c_parent[cv] = cu
                        c_curr = c_next
                    record_ppr_rows_if_scoped(self,"concept",cam_concept_before,len(canonical_concept_neighbors))
                # Находим лучшую многошаговую ассоциативную цепочку (длины >= 3: Concept A -> Concept B -> Concept C),
                # взвешенную по стационарным вероятностям Personalized PageRank
                best_chain: List[str] = []
                best_chain_score = -1.0
                for c_end, sc_end in sorted(c_curr.items()):
                    if c_end in c_seeds:
                        continue
                    path = [c_end]
                    cur = c_end
                    while cur in c_parent and c_parent[cur] != cur:
                        cur = c_parent[cur]
                        path.append(cur)
                    cand_chain = list(reversed(path))[:8]
                    # Бонус за многошаговый переход (>= 3 узлов в цепочке: A -> B -> C)
                    hop_bonus = 10.0 if len(cand_chain) >= 3 else 1.0
                    chain_score = hop_bonus * sum(c_curr.get(node, 0.0) for node in cand_chain[1:])
                    if chain_score > best_chain_score:
                        best_chain_score = chain_score
                        best_chain = cand_chain
                # Seed concepts are independent origins, not a path.
                concept_chain = best_chain if best_chain else [min(c_seeds)]

        # 4. Восстанавливаем цепочку эпизодов от seed до лучшего косвенно активированного эпизода
        seed_set = set(p0_ep.keys())
        multi_hop_ep_chain: List[int] = []
        for eid, _ in ranked_eps:
            if eid not in seed_set and eid in parent_map:
                chain = [eid]
                cur = eid
                while cur in parent_map and parent_map[cur] != cur:
                    cur = parent_map[cur]
                    chain.append(cur)
                if cur not in seed_set:
                    continue
                candidate = list(reversed(chain))[:8]
                if not multi_hop_ep_chain:
                    multi_hop_ep_chain = candidate
                if len(candidate) >= 3:
                    multi_hop_ep_chain = candidate
                    break
        # No reachable non-seed means no witnessed path. Ranked episodes remain
        # available separately, but must not be presented as a graph chain.

        record_dht_graph_if_scoped(self, tuple(p0_ep), ranked_eps, multi_hop_ep_chain, concept_chain)
        finish_temporal_query_if_scoped(self, cam_temporal, tuple(p0_ep), ranked_eps, multi_hop_ep_chain)
        return {
            "ranked_episode_ids": [eid for eid, _ in ranked_eps],
            "ranked_scores": [round(float(sc), 5) for _, sc in ranked_eps],
            "concept_chain": concept_chain,
            "multi_hop_chain_ids": multi_hop_ep_chain,
            "iterations": n_iters,
            "status": "seeded",
        }

    def store_from_tensors(
        self,
        ec: torch.Tensor,
        dg: torch.Tensor,
        ca3: torch.Tensor,
        salience: float = 1.0,
        ca1_mismatch: float = 0.1,
        temporal: Optional[torch.Tensor] = None,
    ) -> int:
        """Адаптер для прямой записи тензоров гиппокампа (ec, dg, ca3, контекст) в 4 шарда.

        `temporal` — четвёртая модальность (контекст). Без него шард 3 честно
        вырождается в EC (и это видно по совпадению кодов 0 и 3).
        """
        slot_codes = [
            self.vector_to_block_code(ec, shard_idx=0),
            self.vector_to_block_code(dg, shard_idx=1),
            self.vector_to_block_code(ca3, shard_idx=2),
            self.vector_to_block_code(ec if temporal is None else temporal, shard_idx=3),
        ]
        return self.store_composite_episode(slot_codes, salience=salience, ca1_mismatch=ca1_mismatch)

    def retrieve_multiprobe(
        self,
        query_slot_codes: List[Tuple[int, ...]],
        ca1_mismatch: float = 0.25,
        top_k: int = 5,
    ) -> Dict[str, object]:
        """Поиск по LSH-корзинам четырёх шардов.

        `top_scores` — salience-weighted ranking scores, не вероятности.
        `speedup_vs_flat_scan` сравнивает число просмотренных записей с полным
        проходом по каждому эпизоду в каждом шарде; при нуле просмотренных
        записей отношение математически не определено и возвращается как None.
        """
        from ..research.cam_dht_version import dht_eligible_if_scoped, record_dht_version_if_scoped
        cam_allowed = dht_eligible_if_scoped(self)
        from ..research.cam_eligible_bucket import expanded_buckets_if_scoped, prune_empty_bucket_scan_if_scoped
        cam_prune_empty = prune_empty_bucket_scan_if_scoped(self, cam_allowed)
        n_probes = self.adaptive_num_probes(ca1_mismatch)
        candidate_scores: Dict[int, float] = {}
        candidate_shards: Dict[int, set] = {}
        inspected_records = 0

        for s_idx in range(self.n_shards):
            q_code = query_slot_codes[s_idx % len(query_slot_codes)]
            probed_buckets = set()
            for p in range(n_probes):
                probed_buckets.add(self._lsh_bucket(q_code, probe_offset=p))
            if n_probes >= 2:
                b_id2 = (q_code[4] * 131 + q_code[5] * 37 + q_code[6] * 7 + q_code[7]) % self.n_lsh_buckets
                probed_buckets.add(int(b_id2))

            probed_buckets=expanded_buckets_if_scoped(self,s_idx,probed_buckets,cam_allowed)
            # Authenticated empty scope => no candidate can pass eligibility.
            # Keep actual probe addresses and native receipt, but visit zero
            # bucket records. Unscoped and nonempty paths are unchanged.
            if cam_prune_empty:
                continue
            seen_in_shard = set()
            # Native block_similarity is a pure scalar function of a code and
            # the fixed query/shard. Repeated addresses are common; share only
            # its result, never episode votes/salience or inspected-record counts.
            # Keep custom/overridden similarity hooks on their original path.
            similarity_fn = self.block_similarity
            from ..research.cam_dht_batch_similarity import defer_shard_if_scoped, score_actual_candidates
            cam_deferred = [] if defer_shard_if_scoped(self, similarity_fn) else None
            similarity_cache = ({} if getattr(similarity_fn, "__func__", None)
                                is SBCVSAShardedHippocampus.block_similarity else None)
            cache_hits = 0
            # Hoist the live-receipt lookups out of the membership hot loop.
            get_live = self.episodes_vsa.get
            get_source = getattr(self, "episode_slot_codes", {}).get
            for b_id in sorted(probed_buckets):
                for ep_id, stored_code, sal in self.shard_buckets[s_idx].get(b_id, ()):
                    inspected_records += 1
                    if ep_id in seen_in_shard:
                        continue
                    # Same identity check as _current_bucket_entry. Compare the
                    # ordinary tuple case directly; only legacy representation
                    # mismatches need explicit tuple conversion.
                    live = get_live(ep_id)
                    if live is None or live[1] != sal:
                        continue
                    source = get_source(ep_id)
                    if source:
                        canonical = source[s_idx % len(source)]
                        if stored_code != canonical and tuple(stored_code) != tuple(canonical):
                            continue
                    seen_in_shard.add(ep_id)
                    if cam_allowed is not None and ep_id not in cam_allowed:
                        continue
                    if cam_deferred is not None:
                        cam_deferred.append((ep_id,stored_code,sal))
                        continue
                    if similarity_cache is None:
                        sim = similarity_fn(q_code, stored_code, sparse_activity=(s_idx == 1))
                    else:
                        code_key = tuple(stored_code)
                        sim = similarity_cache.get(code_key)
                        if sim is None:
                            sim = similarity_fn(q_code, stored_code, sparse_activity=(s_idx == 1))
                            similarity_cache[code_key] = sim
                            # Bound cache overhead on mostly unique addresses.
                            # This changes only reuse, never ranking or evidence.
                            if len(similarity_cache) >= 32 and cache_hits < 4:
                                similarity_cache = None
                        else:
                            cache_hits += 1
                    if sim >= 0.25:
                        candidate_scores[ep_id] = candidate_scores.get(ep_id, 0.0) + sim * (1.0 + 0.05 * sal)
                        candidate_shards.setdefault(ep_id, set()).add(s_idx)
            if cam_deferred is not None:
                scores=score_actual_candidates(self,q_code,cam_deferred,
                    sparse_activity=(s_idx==1),similarity_fn=similarity_fn)
                for (ep_id,_,sal),sim in zip(cam_deferred,scores,strict=True):
                    if sim>=0.25:
                        candidate_scores[ep_id]=candidate_scores.get(ep_id,0.0)+sim*(1.0+0.05*sal)
                        candidate_shards.setdefault(ep_id,set()).add(s_idx)

        ranked = heapq.nsmallest(max(1, top_k), candidate_scores.items(),
                                 key=lambda kv: (-kv[1], kv[0]))
        record_dht_version_if_scoped(self, ranked, inspected_records)
        flat_scan_records = len(self.episodes_vsa) * self.n_shards
        speedup = (round(float(flat_scan_records) / float(inspected_records), 3)
                   if flat_scan_records > 0 and inspected_records > 0 else None)
        return {
            "top_episode_ids": [ep_id for ep_id, _ in ranked],
            "top_scores": [round(sc / self.n_shards, 4) for _, sc in ranked],
            # Число РАЗНЫХ шардов, которые подтвердили эпизод: прямая метрика
            # мультимодальности (раньше максимум был 2 из 4 — два шарда были копией EC).
            "top_shard_hits": [len(candidate_shards.get(ep_id, ())) for ep_id, _ in ranked],
            "n_probes_used": n_probes,
            "inspected_records": inspected_records,
            "flat_scan_records": int(flat_scan_records),
            "speedup_vs_flat_scan": speedup,
        }

    def two_clock_replay_step(self, ep_id: int, reverse: bool = False) -> Dict[str, object]:
        """Двухчасовой реплей (`Two-Clock θ/γ Replay`) + Двунаправленный реплей Коэне–Хассельмо (`Lab.html F#21`, Koene & Hasselmo 2008):
        - Каждый вызов продвигает быстрые γ-часы (25 мс, локальное достраивание шарда);
        - Поддерживает как проспективный прямой (`reverse=False`), так и ретроспективный обратный (`reverse=True`)
          порядок развёртывания, фазово привязанный к медленным θ-часам;
        - Каждый 5-й γ-такт (125 мс = полный θ-цикл) выполняет кросс-шардовую сборку
          эпизода через точное развязывание `unbind(bound_code, role_code)`."""
        if not 1 <= self.n_shards <= len(self.SHARD_NAMES):
            raise ValueError("Invalid DHT replay shard geometry")
        ep_id = _dht_episode_identity(ep_id)
        self.gamma_tick_counter += 1
        raw_focus = (self.gamma_tick_counter - 1) % self.n_shards
        shard_focus = (self.n_shards - 1 - raw_focus) if reverse else raw_focus
        is_theta_sync = (self.gamma_tick_counter % 5) == 0
        theta_phase_rad = round(2.0 * math.pi * ((self.gamma_tick_counter % 5) / 5.0), 4)
        recovered_fillers: List[Tuple[int, ...]] = []
        recovered_shard_indices: List[int] = []
        if ep_id in self.episodes_vsa:
            bound_codes, _ = self.episodes_vsa[ep_id]
            shard_order = list(reversed(range(self.n_shards))) if reverse else list(range(self.n_shards))
            if is_theta_sync:
                self.theta_bindings_completed += 1
                for s_idx in shard_order:
                    recovered_fillers.append(self.unbind(bound_codes[s_idx], self.role_codes[s_idx]))
                    recovered_shard_indices.append(int(s_idx))
            else:
                recovered_fillers.append(self.unbind(bound_codes[shard_focus], self.role_codes[shard_focus]))
                recovered_shard_indices.append(int(shard_focus))
        return {
            "episode_id": int(ep_id),
            "gamma_tick": self.gamma_tick_counter,
            "active_shard": self.SHARD_NAMES[shard_focus],
            "direction": "retrospective_reverse" if reverse else "prospective_forward",
            "theta_phase_rad": theta_phase_rad,
            "is_theta_composite_sync": is_theta_sync,
            "recovered_fillers": recovered_fillers,
            "recovered_shard_indices": recovered_shard_indices,
            "recovered_fillers_count": len(recovered_fillers),
            "theta_bindings_completed": self.theta_bindings_completed,
        }

    def route_contextual_replay(
        self,
        cue_modality: str = "temporal_sequence",
        seed_concepts: Optional[List[str]] = None,
        seed_episode_ids: Optional[List[int]] = None,
        replay_inactivation_threshold: float = 0.45,
        query_slot_codes: Optional[List[Tuple[int, ...]]] = None,
    ) -> Dict[str, object]:
        """Lab.html F#15 (HECATE on P3), F#19 (NOX, accepted on P3), F#21 (NOX on P2):
        1. Лёгкий контекстный маршрутизатор (`F#15`), переключающий без дублирования памяти между:
           - последовательным временны́м реплеем (`prospective_forward` / `retrospective_reverse`, Koene & Hasselmo 2008)
           - и ассоциативным достраиванием паттерна (`associative_ppr`, HippoRAG `O(K)` join).
           `query_slot_codes` — код запроса (4 модальности): без него маршрутизация идёт только
           по сидам, и метрики извлечения честно возвращают `None` (измерять нечего).
        2. Сонный мета-порог инактивации (`replay_inactivation_threshold`, `F#19`): задаёт,
           сколько эпизодов вообще разворачивается в тишине.

        Что здесь измерено, а что нет (2026-11-13, после ревью):
          * `silent_period_compute_saving` = 1 − `inspected_records` / `index_size()`:
            просмотренные записи LSH против полного свипа всех bucket memberships.
            Вторичные корзины входят в оба счётчика; запрос посещает подмножество
            bucket IDs, поэтому метрика лежит в [0, 1]. Возвращает `None` без запроса
            или при пустом индексе.
          * `replay_unbind_fidelity` — доля распакованных филлеров, совпавших с исходными
            кодами шарда. Это проверка целостности адреса (checksum), а НЕ точность
            извлечения: SBC-VSA обратим по построению, метрика падает только при порче памяти.
          * `sequence_retrieval_accuracy` — `None`: в этой функции нет запроса и ground truth
            для «правильной последовательности», поэтому выдумывать число запрещено (старое
            значение 0.96 было литеральной константой).
        """
        # The PPR fallback and the retrieval receipt use the same query and
        # probe budget. Compute once; PPR consumes exactly the first three
        # results as before, while the receipt counts every actual inspection.
        thr = max(0.0, min(1.0, _finite_sleep_scalar(
            replay_inactivation_threshold, "replay inactivation threshold")))
        retrieval = (self.retrieve_multiprobe(query_slot_codes, ca1_mismatch=0.35, top_k=5)
                     if query_slot_codes else None)
        ppr_out = self.ppr_associative_recall(
            seed_episode_ids=seed_episode_ids,
            seed_concepts=seed_concepts,
            query_slot_codes=query_slot_codes,
            top_k=5,
            _query_retrieval=retrieval,
        )
        ranked_ids = list(ppr_out["ranked_episode_ids"])
        inspected_records = int(retrieval["inspected_records"]) if retrieval else 0

        is_retrospective = ("retro" in cue_modality.lower()) or ("reward" in cue_modality.lower())
        ordered_replay_ids = list(reversed(ranked_ids)) if is_retrospective else list(ranked_ids)

        # Порог инактивации — реальный рычаг: сколько эпизодов разворачивается в тишине (F#19).
        n_replay = max(1, int(round(3.0 * (1.0 - 0.65 * thr))))
        replayed_ids = ordered_replay_ids[:n_replay]

        theta_locked_steps = []
        for eid in replayed_ids:
            for _ in range(5):
                theta_locked_steps.append(self.two_clock_replay_step(int(eid), reverse=is_retrospective))

        # 1) Целостность адреса при реплее: распакованный филлер против ИСХОДНОГО кода шарда
        #    (сравнение с самим unbind было бы тавтологией).
        correct = 0
        total = 0
        for st in theta_locked_steps:
            source = self.episode_slot_codes.get(int(st["episode_id"]))
            if source is None:          # эпизод без записанных исходных кодов
                continue
            for shard_idx, filler in zip(st["recovered_shard_indices"], st["recovered_fillers"]):
                if shard_idx >= len(source):
                    continue
                total += 1
                correct += int(tuple(filler) == tuple(source[shard_idx]))
        unbind_fidelity = round(correct / total, 4) if total else None

        # 2) Экономия тишины — измеренная цена join-а против полного свипа индекса.
        records_full = self.index_size()
        silent_compute_saving = (round(1.0 - inspected_records / float(records_full), 4)
                                 if query_slot_codes and records_full > 0 else None)

        return {
            "routed_mode": "retrospective_reverse" if is_retrospective else (
                "associative_pattern_completion" if "assoc" in cue_modality.lower() else "prospective_forward"
            ),
            "ranked_replay_candidates": ordered_replay_ids,
            "replayed_episode_sequence": replayed_ids,
            "replayed_episode_count": len(replayed_ids),
            "concept_chain": ppr_out["concept_chain"],
            "ppr_status": str(ppr_out.get("status", "unknown")),
            "theta_phase_locked": bool(any(s["is_theta_composite_sync"] for s in theta_locked_steps)),
            "silent_period_compute_saving": silent_compute_saving,
            "silent_compute_records_inspected": inspected_records,
            "silent_compute_records_full_sweep": int(records_full),
            "silent_compute_ops_replay": int(sum(s["recovered_fillers_count"] for s in theta_locked_steps)),
            "replay_unbind_fidelity": unbind_fidelity,
            "replay_unbind_n": int(total),
            "sequence_retrieval_accuracy": None,
            "sequence_retrieval_measurement": "unavailable:no_ground_truth",
            "replay_inactivation_threshold": round(thr, 4),
        }



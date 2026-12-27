"""Merged dual-system hippocampus (hippocampusidea.md; ARCHITECTURE_MAPPING §8).

Консолидация четырёх реализаций гиппокампа (nw8 rate-based, nw9 async-Hopfield +
theta-timing + explore-recall, nw10 трисинаптический + concept cells + VSA-DHT) в
один модуль, обслуживающий дуальную систему мышления (Kahneman System 1/2):

    Fast Drafter (System 1)  <- WorkingMemory: MergedLaplaceBank + θ-γ indexer
    Slow Verifier (System 2) <- EpisodicCore: nw10 Hippocampus (EC→DG→CA3→CA1,
                                нейрогенез, temporal STDP, concept cells, щит Фузи,
                                SWR/REM) + VSA-DHT multiprobe + HippoRAG PPR
    Arbiter / GW             <- NoveltyArbiter: CA1 mismatch → DA/NE,
                                EC-similarity heuristic → diagnostic proposal

Принципы (целевая архитектура L1→L2):
  * композиция вместо наследования; один механизм = один владелец;
  * живой nw10 episodic core переиспользуется, а не дублируется;
  * оживают пути, которые в v19 только записывались, но не читались
    (VSA-DHT retrieval, HippoRAG PPR, θ-γ indexer, Laplace elapsed-time);
  * opt-in: модуль не меняет живой путь v19 и не трогает мастер-чекпоинт.

CLS (McClelland, McNaughton & O'Reilly 1995): быстрая эпизодическая память (CA3)
и медленная неокортикальная память работают как дополняющие системы.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from collections.abc import Sequence
import math
from typing import Dict, List, Optional, Tuple

import torch

from ..config import HippocampusCfg
from .laplace import (_prepare_laplace_step, _temporal_mean,
                      _temporal_time_cells, _temporal_readouts)
from .hippocampus import (
    CompositionalThetaGammaIndexer,
    Hippocampus,
    HippoOut,
    SWR_ADENOSINE_THRESHOLD,
    SWR_ACH_MAX,
    valid_language_replay_payload,
    _language_token_identity,
    _validate_waking_scalars,
)


# ---------------------------------------------------------------------------
# Fast Drafter (System 1): рабочая память
# ---------------------------------------------------------------------------
class MergedLaplaceBank:
    """Консолидация nw9 LaplaceTimingBank + nw10 LaplaceBank в один владелец.

    Спектр клеток времени Shankar & Howard (2012): геометрический спектр
    экспоненциальных интеграторов τ_k = τ_min·c^k — дискретное преобразование
    Лапласа входного потока, память O(K·D). Объединяет:
      * time_cells      — разностный фильтр Поста-Виддера (когда появился вход);
      * context_summary — средний профиль (nw9);
      * slow_profile    — медленная половина спектра → длинный контекст (nw10);
      * estimate_elapsed_time — оценка давности признака по отношению шкал (nw9, У-5).

    `dt`, `tau_min` и `tau_max` выражаются в одинаковых единицах. Шкалы tau
    геометрически упорядочены и непериодичны; разностный `time_cells()` использует репликацию
    крайних шкал, а не перенос медленной шкалы к быстрой.
    """

    def __init__(self, feature_dim: int, num_scales: int = 8,
                 tau_min: float = 4.0, tau_max: float = 512.0, dt: float = 1.0):
        self.feature_dim = int(feature_dim)
        self.num_scales = max(2, int(num_scales))
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if (not math.isfinite(float(tau_min)) or not math.isfinite(float(tau_max))
                or float(tau_min) <= 0.0 or float(tau_max) <= float(tau_min)):
            raise ValueError("MergedLaplaceBank requires finite 0 < tau_min < tau_max")
        if not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be finite and positive")
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.dt = float(dt)
        taus = torch.exp(torch.linspace(
            math.log(self.tau_min), math.log(self.tau_max), self.num_scales))
        self.taus = taus
        self.alphas = torch.exp(-self.dt / taus).view(-1, 1, 1)  # [K,1,1]
        self.state: Optional[torch.Tensor] = None                # [K,B,F]

    def reset_state(self, batch: int = 1, device=None, dtype=torch.float32) -> None:
        if int(batch) <= 0:
            raise ValueError("batch must be positive")
        if not dtype.is_floating_point:
            raise ValueError("LaplaceBank state dtype must be floating point")
        if self.alphas.dtype != dtype:
            # Reset across precision domains from the configured FP32 decay,
            # not from an already quantized FP16/BF16 copy. Keep same-dtype
            # resets bit-identical, including restored explicit alpha state.
            alpha = torch.exp(-self.dt / self.taus.detach().to(device="cpu", dtype=torch.float32)).view(-1, 1, 1)
            self.alphas = alpha.to(device=device, dtype=dtype)
        else:
            self.alphas = self.alphas.to(device=device, dtype=dtype)
        self.state = torch.zeros(self.num_scales, batch, self.feature_dim,
                                 device=device, dtype=dtype)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,F] → обновлённое состояние [K,B,F]."""
        self.alphas, self.state = _prepare_laplace_step(self, x)
        return self.state

    def time_cells(self) -> torch.Tensor:
        if self.state is None:
            return torch.zeros(self.num_scales, 1, self.feature_dim)
        return _temporal_time_cells(self.state)

    def context_summary(self) -> torch.Tensor:
        if self.state is None:
            return torch.zeros(1, self.feature_dim)
        return _temporal_mean(self.state)

    def slow_profile(self) -> torch.Tensor:
        if self.state is None:
            return torch.zeros(1, self.feature_dim)
        k0 = self.num_scales // 2
        return _temporal_mean(self.state[k0:])

    def estimate_elapsed_time(self, feature_idx: int, batch_idx: int = 0) -> float:
        """Давность признака: отношение медленной/быстрой шкал → log / (1/τ_fast - 1/τ_slow)."""
        if self.state is None:
            return 0.0
        col = self.state[:, batch_idx, feature_idx]
        # FP16 cannot represent the historical 1e-8 clamp. Promote only the
        # elapsed-time diagnostic (not the recurrence or stored state).
        if col.dtype == torch.float16:
            col = col.float()
        col = col.clamp_min(1e-8)
        k_fast, k_slow = min(1, self.num_scales - 2), self.num_scales - 1
        inv_diff = (1.0 / float(self.taus[k_fast])) - (1.0 / float(self.taus[k_slow]))
        if abs(inv_diff) < 1e-9:
            return 0.0
        ratio = float((col[k_slow] / col[k_fast]).item())
        if ratio <= 1.0:
            return 0.0
        if not math.isfinite(ratio):
            slow, fast = float(col[k_slow]), float(col[k_fast])
            if not (math.isfinite(slow) and math.isfinite(fast)):
                raise ValueError("Elapsed-time state must be finite")
            # A finite pair can still overflow its ratio. Subtract logs
            # only on that path; retain historical FP32 ordinary results.
            return max(0.0, (math.log(slow) - math.log(fast)) / inv_diff)
        return max(0.0, math.log(ratio) / inv_diff)


class ThetaClock:
    """Тета-осциллятор гиппокампа (~7 Гц) с выравниванием по токенам (порт nw9).

    Биология: тета-цикл (~143 мс) делится на пик (кодирование, высокий ACh) и
    спад/впадину (извлечение, низкий ACh). Проблема текста: при dt=1 мс и 1 шаг =
    1 токен реколл разрешён лишь раз в 143 токена — контекст коры (~32 токена)
    к тому моменту мёртв. Режимы (рантайм, веса не затрагиваются):
      * baseline — 143 шага на цикл (исходные 7 Гц);
      * fast     — цикл = cycle_steps шагов при тех же 7 Гц (масштаб времени);
      * token    — фаза строго от счётчика токенов (1 токен = 1/cycle_steps цикла).
    """

    def __init__(self, freq_hz: float = 7.0, dt: float = 1.0,
                 mode: str = "token", cycle_steps: float = 8.0):
        self.freq_hz = float(freq_hz)
        self.base_dt = float(dt)
        if (not math.isfinite(self.freq_hz) or self.freq_hz <= 0.0
                or not math.isfinite(self.base_dt) or self.base_dt <= 0.0):
            raise ValueError("ThetaClock frequency and dt must be finite and positive")
        self.dt = float(dt)
        self.t = 0.0
        self._retrieved_in_cycle = False
        self._last_phase_sign = 1.0
        self._token_index = 0
        self._mode = "baseline"
        self._cycle_steps = 0.0
        self.configure(mode, cycle_steps)

    def configure(self, mode: str = "baseline", cycle_steps: float = 0.0) -> None:
        if mode == "baseline":
            self._mode = "baseline"
            self.dt = self.base_dt
            self._cycle_steps = 0.0
        elif mode in ("fast", "token"):
            steps = float(cycle_steps)
            if not math.isfinite(steps) or steps <= 0.0:
                raise ValueError("cycle_steps must be finite and positive")
            self._mode = mode
            self._cycle_steps = steps
            self.dt = self.base_dt if mode == "token" else (1000.0 / self.freq_hz) / steps
        else:
            raise ValueError(f"неизвестный режим тета-тайминга: {mode}")
        self.reset_state()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def cycle_steps(self) -> float:
        if self._mode == "baseline":
            return 1000.0 / (self.freq_hz * self.base_dt)
        return self._cycle_steps

    def reset_state(self) -> None:
        self.t = 0.0
        self._retrieved_in_cycle = False
        self._last_phase_sign = 1.0
        self._token_index = 0

    def step(self, *, token_event: bool = True) -> Dict[str, float]:
        if not isinstance(token_event, bool):
            raise TypeError("token_event must be bool")
        clock_advanced = True
        if self._mode == "token":
            if token_event:
                self._token_index += 1
            else:
                clock_advanced = False
            frac = (self._token_index % self._cycle_steps) / self._cycle_steps
            theta = math.sin(2.0 * math.pi * frac)
            phase = 2.0 * math.pi * frac
        else:
            self.t += self.dt
            two_pi_f = 2.0 * math.pi * self.freq_hz * 1e-3
            theta = math.sin(two_pi_f * self.t)
            phase = (two_pi_f * self.t) % (2.0 * math.pi)
        if theta > 0.0 and self._last_phase_sign <= 0.0:
            self._retrieved_in_cycle = False
        self._last_phase_sign = theta
        is_retrieval = theta <= 0.0
        return {
            "theta": theta,
            "phase": phase,
            "is_retrieval": is_retrieval,
            "is_encoding": not is_retrieval,
            "retrieval_ready": is_retrieval and not self._retrieved_in_cycle,
            "clock_advanced": clock_advanced,
            "clock_domain": "token" if self._mode == "token" else "physical_time",
        }

    def mark_retrieved(self) -> None:
        self._retrieved_in_cycle = True

    def current_theta(self) -> float:
        if self._mode == "token":
            frac = (self._token_index % self._cycle_steps) / self._cycle_steps
            return math.sin(2.0 * math.pi * frac)
        return math.sin(2.0 * math.pi * self.freq_hz * 1e-3 * self.t)

    def is_retrieval_phase(self) -> bool:
        return self.current_theta() <= 0.0

    def retrieval_allowed(self) -> bool:
        """Реколл разрешён на спаде θ и не чаще одного раза за цикл.

        Это и есть гейт «1 реколл за тета-цикл»: без него `mark_retrieved` был
        мёртвым методом, который вызывали только в тестах.
        """
        return bool(self.is_retrieval_phase() and not self._retrieved_in_cycle)


# ---------------------------------------------------------------------------
# Arbiter / Global Workspace: novelty + EC similarity → heuristic proposal
# ---------------------------------------------------------------------------
@dataclass
class ArbiterCfg:
    """Legacy-named thresholds for the uncalibrated EC-similarity heuristic."""
    accept_resonance: float = 0.7    # historical name; this is EC cosine similarity
    unknown_resonance: float = 0.3   # historical name; this is EC cosine similarity
    stick_entropy: float = 0.15      # энтропия ниже → залипание → NE+2-AG рестарт
    mismatch_regenerate: float = 0.3  # CA1 mismatch выше → перегенерация


@dataclass
class ArbiterDecision:
    decision: str          # heuristic label only; no answer-control wiring
    confidence: float      # uncalibrated heuristic score, not answer confidence
    resonance: float
    mismatch: float
    novelty_da: float
    novelty_ne: float
    ne_restart: bool       # сигнал NE+2-AG для выхода из залипания
    reason: str

    @property
    def ec_similarity(self) -> float:
        """Compatibility-safe name for the score historically called resonance."""
        return float(self.resonance)

    @property
    def similarity_semantics(self) -> str:
        return "max_cosine_similarity_over_stored_ec"


class NoveltyArbiter:
    """SON-подобный арбитр дуальной системы (hippocampusidea.md).

    Emits a heuristic proposal from EC similarity, mismatch and entropy.
    The historical ``resonance`` parameter is an alias for max cosine similarity
    against stored EC vectors; it is not CA3 completion or evidence that a draft
    is correct. The decision is telemetry and does not control answer acceptance.
    """

    def __init__(self, cfg: Optional[ArbiterCfg] = None):
        self.cfg = cfg or ArbiterCfg()

    def decide(self, resonance: Optional[float] = None, mismatch: float = 0.0,
               novelty_da: float = 0.0, novelty_ne: float = 0.0,
               entropy: Optional[float] = None, *,
               ec_similarity: Optional[float] = None) -> ArbiterDecision:
        c = self.cfg
        if resonance is not None and ec_similarity is not None:
            raise ValueError("Pass either legacy resonance or ec_similarity, not both")
        similarity = ec_similarity if ec_similarity is not None else resonance
        if similarity is None:
            raise ValueError("An EC similarity score is required")
        for value, name in ((similarity, "EC similarity"), (mismatch, "mismatch"),
                            (novelty_da, "novelty DA"), (novelty_ne, "novelty NE"),
                            (entropy, "entropy")):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        r = float(max(0.0, min(1.0, similarity)))
        m = float(max(0.0, mismatch))
        ne_restart = False
        if r >= c.accept_resonance:
            decision, confidence, reason = "accept", r, "ec_similarity_high"
        elif r < c.unknown_resonance:
            decision, confidence, reason = "unknown", 1.0 - r, "ec_similarity_low"
        else:
            stuck = entropy is not None and float(entropy) < c.stick_entropy
            if stuck:
                decision, confidence, reason = "regenerate", 0.5, "low_entropy_stick"
                ne_restart = True
            elif m > c.mismatch_regenerate:
                decision, confidence, reason = "regenerate", 0.5, "ca1_mismatch_high"
                ne_restart = True
            else:
                decision, confidence, reason = "ask", 0.5, "partial_resonance"
        return ArbiterDecision(
            decision=decision, confidence=float(confidence), resonance=r,
            mismatch=m, novelty_da=float(novelty_da), novelty_ne=float(novelty_ne),
            ne_restart=ne_restart, reason=reason,
        )


# ---------------------------------------------------------------------------
# DualHippocampus: единый фасад дуальной системы
# ---------------------------------------------------------------------------
@dataclass
class DualHippoOut:
    # Fast Drafter (System 1) — рабочая память
    laplace_state: torch.Tensor
    time_cells: torch.Tensor
    context_summary: torch.Tensor
    slow_profile: torch.Tensor
    elapsed_time: float
    theta_gamma_slots: Tuple[int, ...]
    # Slow Verifier (System 2) — эпизодическая память
    hippo: HippoOut
    resonance: float
    recalled_episode_ids: List[int]
    recall_scores: List[float]
    concept_chain: List[str]
    predicted_next: Optional[torch.Tensor]
    # Arbiter / GW
    arbiter: ArbiterDecision
    theta: Dict[str, float] = field(default_factory=dict)

    @property
    def ec_similarity(self) -> float:
        """Explicit alias for the legacy `resonance` output field."""
        return float(self.resonance)


class DualHippocampus:
    """Консолидированный гиппокамп дуальной системы (opt-in поверх живого nw10 core).

    Не меняет живой путь v19: episodic core — тот же nw10 Hippocampus, но теперь
    его распределённая память (VSA-DHT) и граф HippoRAG читаются, а не только
    пишутся; рабочая память (Laplace + θ-γ) и арбитр новизны дают интерфейсы
    Fast Drafter / Slow Verifier / Arbiter из hippocampusidea.md.
    """

    # Prefix disagreement attenuates a prompt-addressed episode instead of
    # abruptly deleting it after the first wrong BPE. CA3/query recall remains
    # the episode gate; the continuation is contextual evidence for the mesh.
    LANGUAGE_PREFIX_MISMATCH_DECAY = 1.0

    def __init__(self, cfg: HippocampusCfg, input_dim: int, seed: int = 0,
                 theta_mode: str = "token", theta_cycle_steps: float = 8.0,
                 laplace_scales: int = 8, arbiter_cfg: Optional[ArbiterCfg] = None):
        self.cfg = cfg
        self.input_dim = int(input_dim)
        self.n_ec = int(cfg.n_ec)
        # Slow Verifier: живой трисинаптический core (без дублирования)
        self.episodic = Hippocampus(cfg, seed)
        # Fast Drafter: рабочая память
        self.laplace = MergedLaplaceBank(self.n_ec, num_scales=laplace_scales)
        self.indexer = CompositionalThetaGammaIndexer(
            n_slots=4, k_per_slot=64, d_slot=max(4, self.n_ec // 4), seed=seed + 7)
        # Общие часы гиппокампа (token-aligned)
        self.theta = ThetaClock(mode=theta_mode, cycle_steps=theta_cycle_steps)
        # Arbiter / GW
        self.arbiter = NoveltyArbiter(arbiter_cfg)
        self.tick_n = 0
        self._language_recall = None
        # Телеметрия θ-гейта: сколько тактов гейт закрыл и сколько реколлов прошло
        self.theta_gate_blocks = 0
        self.theta_recalls = 0

    # -- служебное ---------------------------------------------------------
    def _cosine(self, a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.detach().float().flatten()
        b = b.detach().float().flatten()
        n = min(a.numel(), b.numel())
        if n == 0:
            return 0.0
        a, b = a[:n], b[:n]
        denom = float(a.norm().item() * b.norm().item())
        if denom < 1e-8:
            return 0.0
        return float(torch.dot(a, b).item() / denom)

    def _resonance(self, query_ec: torch.Tensor) -> float:
        """Legacy alias: maximum cosine similarity to stored EC vectors."""
        return self._ec_similarity(query_ec)

    def _ec_similarity(self, query_ec: torch.Tensor) -> float:
        """Maximum cosine similarity to stored EC vectors, not CA3 completion."""
        if not self.episodic.episodes:
            return 0.0
        query = query_ec.detach().float().flatten()
        if query.numel() == 0:
            return 0.0

        # Epoch snapshots may contain older EC widths. Group by the pairwise
        # comparison width to preserve the previous min-length cosine contract.
        groups: Dict[int, List[torch.Tensor]] = {}
        for episode in self.episodic.episodes:
            vector = episode[0].detach().float().flatten()
            width = min(query.numel(), vector.numel())
            if width:
                groups.setdefault(width, []).append(vector[:width])

        best = 0.0
        for width, vectors in groups.items():
            matrix = torch.stack(vectors)
            q = query[:width]
            denom = matrix.norm(dim=1) * q.norm()
            scores = torch.where(
                denom >= 1e-8,
                (matrix @ q) / denom.clamp_min(1e-8),
                torch.zeros_like(denom),
            )
            best = max(best, float(scores.max().item()))
        return best

    def _bind_context(self, ec: torch.Tensor, salience: float, learn: bool) -> Tuple[int, ...]:
        """Квантует EC в ролевые слоты θ-γ indexer и связывает композиционный след."""
        x = ec.detach().float().flatten()
        d_slot = self.indexer.d_slot
        slot_ids: List[int] = []
        for m in range(self.indexer.n_slots):
            chunk = x[m * d_slot:(m + 1) * d_slot]
            if chunk.numel() < d_slot:
                chunk = torch.nn.functional.pad(chunk, (0, d_slot - chunk.numel()))
            chunk = chunk / chunk.norm().clamp(min=1e-6)
            sims = self.indexer.codebooks[m] @ chunk
            slot_ids.append(int(sims.argmax().item()))
        return self.indexer.encode_and_bind(tuple(slot_ids), salience=salience, learn=learn)

    # -- Fast Drafter (System 1) -------------------------------------------
    def fast_context(self) -> Dict[str, object]:
        """Контекст рабочей памяти для Fast Drafter (Laplace + θ-γ)."""
        return {
            "laplace_state": self.laplace.state,
            "time_cells": self.laplace.time_cells(),
            "context_summary": self.laplace.context_summary(),
            "slow_profile": self.laplace.slow_profile(),
            "compositional_traces": len(self.indexer.compositional_traces),
            "theoretical_capacity": self.indexer.theoretical_capacity(),
        }

    # -- Slow Verifier (System 2) ------------------------------------------
    def verify(self, query_ec: torch.Tensor,
               concepts: Optional[List[str]] = None,
               theta_gate: bool = False, *,
               dg: Optional[torch.Tensor] = None,
               ca3: Optional[torch.Tensor] = None,
               mismatch: Optional[float] = None) -> Dict[str, object]:
        """EC-similarity proxy plus distributed recall and HippoRAG.

        Оживает мёртвый путь v19: VSA-DHT multiprobe (до 9 600 уникальных эпизодов,
        один общий логический пул, индексируемый в четырёх шардах) и
        Personalized PageRank по графу концептов (многошаговые цепочки A→B→C).
        θ-гейт (`theta_gate=True`, живой путь из `tick`): реколл только на спаде θ и
        не чаще одного раза за цикл — после успешного реколла вызывается `mark_retrieved`.
        Четыре кода шардов берутся из РАЗНЫХ модальностей (`episodic.modality_codes`),
        а не из одного и того же вектора `ec` с разными смещениями сэмплирования.
        `ec_similarity` is a query-to-stored-EC cosine proxy; it does not verify
        answer correctness or measure CA3 attractor completion.
        """
        ec = query_ec.detach().float()
        if ec.dim() == 1:
            ec = ec.unsqueeze(0)
        ec_similarity = self._ec_similarity(ec)
        dht = self.episodic.vsa_dht
        if mismatch is None:
            mismatch = (float(self.episodic._last_mismatch)
                        if hasattr(self.episodic, "_last_mismatch") else 0.25)
        dg_q = dg if dg is not None else self.episodic.dg_code(ec, track_usage=False)
        ca3_q = (ca3 if ca3 is not None
                 else torch.relu(dg_q @ self.episodic.w_dg_ca3.t()))
        gate_allowed = True
        if theta_gate:
            gate_allowed = self.theta.retrieval_allowed()
            if not gate_allowed:
                self.theta_gate_blocks += 1
        if gate_allowed:
            # The physical gate blocks both consumers. Modality encoding is
            # pure given DG/CA3, and no blocked path consumes its result.
            slot_codes = self.episodic.modality_codes(ec, dg=dg_q, ca3=ca3_q)
            recall = dht.retrieve_multiprobe(slot_codes, ca1_mismatch=mismatch, top_k=5)
        else:
            slot_codes = None
            recall = {"top_episode_ids": [], "top_scores": [],
                      "n_probes_used": 0, "inspected_records": 0}
        # On the same LSH probe budget, the PPR fallback needs only the
        # first three entries of this already computed top-five result.
        # Different budgets are distinct searches and must not be conflated.
        shared_retrieval = (recall if gate_allowed and recall["n_probes_used"] == dht.adaptive_num_probes(0.35)
                            else None)
        ppr = dht.ppr_associative_recall(
            seed_concepts=concepts if gate_allowed else None,
            query_slot_codes=slot_codes if gate_allowed else None,
            top_k=5, _query_retrieval=shared_retrieval)
        # An associative-only recall also spends the current theta window.
        # Without theta_gate this method remains available for diagnostics.
        if theta_gate and gate_allowed and (recall["top_episode_ids"] or ppr["ranked_episode_ids"]):
            self.theta.mark_retrieved()
            self.theta_recalls += 1
        predicted = None
        if self.episodic.n_stored > 0:
            predicted = self.episodic.ca3_predict_next(ca3_q.mean(0))
        return {
            "ec_similarity": ec_similarity,
            "similarity_semantics": "max_cosine_similarity_over_stored_ec",
            # Keep the old result key for callers/checkpoints that expect it.
            "resonance": ec_similarity,
            "recalled_episode_ids": recall["top_episode_ids"],
            "recall_scores": recall["top_scores"],
            "n_probes_used": recall["n_probes_used"],
            "concept_chain": ppr["concept_chain"],
            "multi_hop_chain_ids": ppr["multi_hop_chain_ids"],
            "ppr_status": str(ppr.get("status", "unknown")),
            "predicted_next": predicted,
            "theta_gate": {"allowed": bool(gate_allowed),
                           "is_retrieval": bool(self.theta.is_retrieval_phase()),
                           "retrieved_in_cycle": bool(self.theta._retrieved_in_cycle),
                           "theta": round(float(self.theta.current_theta()), 4)},
        }

    # -- единый такт -------------------------------------------------------
    def tick(self, ec_in: torch.Tensor, ach: float, adenosine: float,
             learn: bool = True, valence: float = 0.0, salience_boost: float = 0.0,
             concepts: Optional[List[str]] = None,
             entropy: Optional[float] = None,
             token_event: bool = True) -> DualHippoOut:
        """Один когнитивный такт: часы → рабочая память → эпизодический core →
        верификация → арбитр. Возвращает интерфейсы всех трёх систем."""
        _validate_waking_scalars(ach, adenosine, valence, salience_boost)
        if entropy is not None and not math.isfinite(float(entropy)):
            raise ValueError("Entropy must be finite")
        if not isinstance(token_event, bool):
            raise TypeError("token_event must be bool")
        if not isinstance(learn, bool):
            raise TypeError("Waking learn flag must be bool")
        if (not isinstance(ec_in, torch.Tensor) or ec_in.layout != torch.strided
                or ec_in.is_complex() or ec_in.ndim not in (1,2) or ec_in.numel() == 0):
            raise ValueError("Waking input must be a real vector or [batch, coordinate]")
        x = ec_in.detach().float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x_ec = torch.nn.functional.pad(x, (0, max(0, self.n_ec - x.shape[1])))[:, :self.n_ec]
        # Validate the adapted input before either clock or working memory moves.
        native_laplace = (getattr(self.laplace.step, "__func__", None)
                          is MergedLaplaceBank.step)
        if (native_laplace and getattr(self.episodic._prepare_waking_ec, "__func__", None)
                is Hippocampus._prepare_waking_ec):
            x_ec = self.episodic._prepare_waking_ec(x_ec, check_finite=False)
        else:
            x_ec = self.episodic._prepare_waking_ec(x_ec)
        # Native readouts are part of the temporal receipt. A representable
        # recurrence may still overflow a sum or genuinely exceed a readout
        # range. Stage these outputs before either physical clock advances;
        # custom owner overrides retain their original public dispatch.
        native_readouts = (native_laplace and
                           getattr(self.episodic.step, "__func__", None) is Hippocampus.step and
                           getattr(self.verify, "__func__", None) is DualHippocampus.verify and
                           all(getattr(getattr(self.laplace, name), "__func__", None)
                               is getattr(MergedLaplaceBank, name)
                               for name in ("time_cells", "context_summary", "slow_profile")))
        readouts = None
        if native_readouts:
            candidate, safe = _prepare_laplace_step(self.laplace, x_ec, with_readout_bound=True)
            readouts = _temporal_readouts(candidate[1], safe=safe)
        else:
            candidate = _prepare_laplace_step(self.laplace, x_ec) if native_laplace else None
        self.tick_n += 1
        theta_st = self.theta.step(token_event=token_event)
        # Fast Drafter: рабочая память. A failed native recurrence never
        # consumes a cognitive/θ tick or mutates its temporal bank.
        if native_laplace:
            self.laplace.alphas, self.laplace.state = candidate
        else:
            self.laplace.step(x_ec)
        # Slow Verifier: use the already validated native input on the standard
        # path, preserving custom public step overrides on their original path.
        if getattr(self.episodic.step, "__func__", None) is Hippocampus.step:
            hout = self.episodic._step_from_ec(x_ec, ach, adenosine, learn=learn,
                                               valence=valence, salience_boost=salience_boost)
        else:
            hout = self.episodic.step(x_ec, ach, adenosine, learn=learn,
                                      valence=valence, salience_boost=salience_boost)
        self.episodic._last_mismatch = hout.mismatch
        slots = self._bind_context(hout.ec, salience=0.35 + salience_boost, learn=learn)
        # Верификация (оживлённый VSA-DHT + HippoRAG). θ-гейт включён именно на
        # автоматическом пути: не более одного реколла за тета-цикл.
        ver = self.verify(
            hout.ec, concepts=concepts, theta_gate=True,
            dg=hout.dg, ca3=hout.ca3, mismatch=hout.mismatch,
        )
        if ver["theta_gate"]["allowed"] and ver["recalled_episode_ids"]:
            # A returned telemetry/result list is not the owner's retained
            # recall receipt. Callers may edit it without editing memory.
            self._language_recall = (self.tick_n, list(ver["recalled_episode_ids"]),
                                     list(ver["recall_scores"]))
        # Arbiter
        decision = self.arbiter.decide(
            ec_similarity=ver["ec_similarity"], mismatch=hout.mismatch,
            novelty_da=hout.vta_da_burst, novelty_ne=hout.lc_ne_burst, entropy=entropy)
        elapsed = self.laplace.estimate_elapsed_time(0)
        if readouts is None:
            readouts = (self.laplace.time_cells(), self.laplace.context_summary(),
                        self.laplace.slow_profile())
        return DualHippoOut(
            laplace_state=self.laplace.state,
            time_cells=readouts[0],
            context_summary=readouts[1],
            slow_profile=readouts[2],
            elapsed_time=elapsed,
            theta_gamma_slots=slots,
            hippo=hout,
            resonance=ver["ec_similarity"],
            recalled_episode_ids=ver["recalled_episode_ids"],
            recall_scores=ver["recall_scores"],
            concept_chain=ver["concept_chain"],
            predicted_next=ver["predicted_next"],
            arbiter=decision,
            theta=theta_st,
        )

    # -- эпизодическая запись / сон (делегирование живому core) ------------
    def language_evidence(self, out, query, prefix, *, return_diagnostics: bool = False,
                          research_version_route=None, capture_vote_ancestry=False):
        """Decode a recall on observed language episodes. DHT ids are not buffer offsets.

        ``return_diagnostics`` is opt-in so existing callers keep the historical
        two-value contract. The diagnostic reports every gate between an episode
        recall and a Pool C token vote; it does not change retrieval behavior.
        """
        if research_version_route is not None:
            from ziwago.research.versioned_routes import NativeVersionRoute
            if type(research_version_route) is not NativeVersionRoute:
                raise ValueError("Explicit attested research version route required")
        votes = {}
        diagnostics = {
            "recalled_episode_ids": [], "recall_scores": [], "retained_previous_tick": False,
            "language_payload_count": 0, "linked_payload_count": 0,
            "prefix_matching_payload_count": 0, "compared_episode_count": 0,
            "prefix_recovery_payload_count": 0, "prefix_mismatch_total": 0,
            "episode_comparisons": [], "positive_vote_count": 0,
        }

        vote_owners = {}
        def result(status):
            if capture_vote_ancestry:
                diagnostics["vote_owner_episode_ids"] = {
                    token: sorted(owners) for token, owners in vote_owners.items()
                }
            diagnostics["status"] = status
            diagnostics["positive_vote_count"] = len(votes)
            if research_version_route is not None and "research_version_route" not in diagnostics:
                diagnostics["research_version_route"] = {
                    "status": "native_" + status, "selected_episode_id": None,
                    "injected_episode_ids": (), "execution_permitted": False,
                    "release_permitted": False,
                }
            if return_diagnostics:
                return votes, status, diagnostics
            return votes, status

        if out is None:
            return result("no_recall")
        def valid_recall(ids, scores):
            return (isinstance(ids, (list, tuple)) and isinstance(scores, (list, tuple))
                    and len(ids) == len(scores)
                    and all(type(i) is int and i >= 0 for i in ids)
                    and len(set(ids)) == len(ids)
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                            and math.isfinite(float(v)) for v in scores))

        ids, scores = out.recalled_episode_ids, out.recall_scores
        if not valid_recall(ids, scores):
            return result("invalid_recall_receipt")
        diagnostics["recalled_episode_ids"] = [int(i) for i in ids]
        diagnostics["recall_scores"] = [float(v) for v in scores]
        retained = False
        if not ids:
            recall = getattr(self, "_language_recall", None)
            cycle = (self.theta._cycle_steps if self.theta.mode == "token"
                     else 1000.0 / (self.theta.freq_hz * self.theta.dt))
            if (isinstance(recall, (tuple, list)) and len(recall) == 3
                    and type(recall[0]) is int and 0 <= self.tick_n - recall[0] < cycle):
                ids, scores = recall[1:]
                if not valid_recall(ids, scores):
                    return result("invalid_recall_receipt")
                retained = bool(ids)
                diagnostics["recalled_episode_ids"] = [int(i) for i in ids]
                diagnostics["recall_scores"] = [float(v) for v in scores]
                diagnostics["retained_previous_tick"] = retained
            if not ids:
                return result("no_recall")
        if (not isinstance(query, torch.Tensor) or query.numel() != 64
                or not query.is_floating_point()):
            return result("invalid_query")
        # A prefix is observed ordered token identity, not a numerically
        # similar scalar. Never turn bools, floats, strings or vector aliases
        # into exact matches (or treat them as genuine recovery mismatches).
        if (isinstance(prefix, (str, bytes, bytearray))
                or not (isinstance(prefix, Sequence)
                        or getattr(prefix, "ndim", None) == 1)):
            return result("invalid_prefix_identity")
        try:
            prefix = tuple(_language_token_identity(token) for token in prefix)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return result("invalid_prefix_identity")
        predicted = out.predicted_next
        if predicted is None:
            return result("no_ca3_prediction")
        predicted = predicted.detach().float().flatten()
        predicted = predicted - predicted.mean()
        if not bool(predicted.any()):
            return result("uninformative_ca3_prediction")
        if research_version_route is not None:
            version_report = research_version_route.report(self.episodic, ids)
            diagnostics["research_version_route"] = version_report
            if version_report["status"] != "eligible_recalled_version":
                return result("research_version_" + version_report["status"])
            selected = version_report["selected_episode_id"]
            # Restrict only existing recall evidence, retain its native score.
            # Do not synthesize a missing address, match or output token.
            recalled = {selected: scores[ids.index(selected)]}
        else:
            recalled = dict(zip(ids, scores))
        linked = continuation = recovered_prefix = False
        max_continuation = 16
        matches = []
        owners = Counter()
        for episode_idx, episode in enumerate(self.episodic.episodes):
            if len(episode) <= 5 or not isinstance(episode[5], dict):
                continue
            payload = episode[5]
            diagnostics["language_payload_count"] += 1
            raw_id = payload.get("dht_episode_id")
            # Repair recognizes decimal-string legacy claims. Count such a
            # claim as contested ownership, but do not grant it vote authority
            # until that explicit repair normalizes it to a native integer.
            try:
                episode_id = raw_id if type(raw_id) is int else int(raw_id) if isinstance(raw_id, str) else None
            except ValueError:
                episode_id = None
            if episode_id in recalled:
                matches.append((episode_idx, episode, payload, episode_id))
                owners[episode_id] += 1
        live_ids = self.episodic.vsa_dht.episodes_vsa
        valid_payloads = {}
        candidates = []
        for episode_idx, episode, payload, episode_id in matches:
            if (episode_id in live_ids and owners[episode_id] == 1
                    and type(payload.get("dht_episode_id")) is int):
                valid_payloads[episode_idx] = valid_language_replay_payload(payload)
                if valid_payloads[episode_idx] and len(prefix) < len(payload["target_ids"]):
                    candidates.append((episode_idx, episode, episode_id))
        address_valid = self.episodic.check_language_owner_addresses(candidates)
        for episode_idx, episode, payload, episode_id in matches:
            linked = True
            diagnostics["linked_payload_count"] += 1
            weight = recalled[episode_id]
            # Older inconsistent snapshots can still contain stale or
            # contested DHT ownership. Never turn one recalled address into
            # contradictory token votes when the authoritative owner is unknown.
            if (episode_id not in live_ids or owners[episode_id] != 1
                    or type(payload.get("dht_episode_id")) is not int):
                diagnostics["episode_comparisons"].append({
                    "episode_idx": int(episode_idx), "dht_episode_id": episode_id,
                    "status": "unresolved_dht_ownership",
                })
                continue
            if not valid_payloads.get(episode_idx, False):
                diagnostics["episode_comparisons"].append({
                    "episode_idx": int(episode_idx),
                    "dht_episode_id": int(payload.get("dht_episode_id", -1)),
                    "status": "invalid_language_payload",
                })
                continue
            # A valid legacy payload can still contain scalar integer
            # tensors. Canonicalize their dictionary keys by value, never by
            # tensor object identity, after replay admission checked the IDs.
            targets = tuple(_language_token_identity(t) for t in payload["target_ids"])
            if len(prefix) >= len(targets):
                continue
            if not address_valid.get(episode_idx, False):
                diagnostics["episode_comparisons"].append({
                    "episode_idx": int(episode_idx), "dht_episode_id": episode_id,
                    "status": "inconsistent_dht_owner_address",
                })
                continue
            mismatch_count = sum(
                int(expected != actual)
                for expected, actual in zip(targets[:len(prefix)], prefix))
            continuation = True
            diagnostics["prefix_mismatch_total"] += mismatch_count
            if mismatch_count == 0:
                diagnostics["prefix_matching_payload_count"] += 1
            else:
                diagnostics["prefix_recovery_payload_count"] += 1
            stored_query_ca3 = payload.get(
                "query_ca3_prediction", payload.get("query_ca3_pattern"))
            if isinstance(stored_query_ca3, torch.Tensor):
                pattern = stored_query_ca3.detach().float().flatten().to(predicted)
                pattern_source = ("query_ca3_prediction"
                                  if "query_ca3_prediction" in payload
                                  else "legacy_query_ca3_pattern")
            else:
                # Earlier episodes stored the CA3 end-state only. Keep reading
                # them, but new language episodes should use the matched query
                # state written alongside their language payload.
                pattern = episode[2].detach().float().flatten().to(predicted)
                pattern_source = "episode_ca3_state"
            if pattern.numel() != predicted.numel():
                diagnostics["episode_comparisons"].append({
                    "episode_idx": int(episode_idx),
                    "dht_episode_id": int(payload.get("dht_episode_id", -1)),
                    "recall_weight": float(weight),
                    "prefix_match": mismatch_count == 0,
                    "prefix_mismatch_count": int(mismatch_count),
                    "ca3_pattern_source": pattern_source,
                    "status": "ca3_dimension_mismatch",
                })
                continue
            ca3_match = float(torch.nn.functional.cosine_similarity(
                predicted, pattern - pattern.mean(), dim=0))
            query_match = float(torch.nn.functional.cosine_similarity(
                query.flatten(), payload["query"].flatten().to(query), dim=0))
            if not math.isfinite(ca3_match) or not math.isfinite(query_match):
                diagnostics["episode_comparisons"].append({
                    "episode_idx": int(episode_idx), "dht_episode_id": episode_id,
                    "status": "nonfinite_similarity",
                })
                continue
            prefix_recovery_gain = 1.0 / (
                1.0 + float(self.LANGUAGE_PREFIX_MISMATCH_DECAY) * mismatch_count)
            strength = (min(1.0, max(0.0, weight)) * max(0.0, ca3_match)
                        * max(0.0, query_match) * prefix_recovery_gain)
            diagnostics["compared_episode_count"] += 1
            diagnostics["episode_comparisons"].append({
                "episode_idx": int(episode_idx),
                "dht_episode_id": int(payload.get("dht_episode_id", -1)),
                "recall_weight": float(weight),
                "prefix_match": mismatch_count == 0,
                "prefix_mismatch_count": int(mismatch_count),
                "prefix_recovery_gain": prefix_recovery_gain,
                "ca3_pattern_source": pattern_source,
                "ca3_match": ca3_match, "query_match": query_match,
                "strength": strength,
                "status": "positive" if strength > 0 else "nonpositive_similarity",
            })
            if strength > 0:
                recovered_prefix = recovered_prefix or mismatch_count > 0
                # Pool C is a short candidate horizon, not an unbounded replay
                # of the stored response. The CA3 match gates the episode;
                # decaying rank weight preserves its sequential continuation.
                for offset, token in enumerate(targets[len(prefix):len(prefix) + max_continuation]):
                    continuation_score = strength * (0.85 ** offset)
                    if capture_vote_ancestry:
                        previous = votes.get(token, 0.0)
                        if continuation_score > previous:
                            vote_owners[token] = {episode_id}
                        elif continuation_score == previous and continuation_score > 0:
                            vote_owners.setdefault(token, set()).add(episode_id)
                    votes[token] = max(votes.get(token, 0.0), continuation_score)
        if votes:
            if recovered_prefix:
                return result("recovered_previous_prefix")
            return result("supported_previous_tick" if retained else "supported")
        if continuation:
            return result("no_positive_similarity")
        return result("no_matching_continuation" if linked else "no_linked_language_payload")

    def store_episode(self, ec: torch.Tensor, dg: torch.Tensor, ca3: torch.Tensor,
                      error: float, uncertainty: float, da_tag: float = 0.0,
                      concepts: Optional[List[str]] = None,
                      language_payload: Optional[Dict[str, object]] = None,
                      context: Optional[torch.Tensor] = None, *,
                      chronology: Optional[Dict[str, object]] = None) -> bool:
        return self.episodic.store_episode(
            ec, dg, ca3, error, uncertainty, da_tag=da_tag,
            concepts=concepts, language_payload=language_payload, context=context,
            chronology=chronology)

    def swr_replay(self, cortical_write=None, learn: bool = True,
                   direction: str = "auto", language_replay_write=None, *,
                   transition_policy: str = "legacy", transition_report=None) -> List[int]:
        return self.episodic.swr_replay(
            cortical_write, learn=learn, direction=direction,
            language_replay_write=language_replay_write,
            transition_policy=transition_policy, transition_report=transition_report)

    def rem_recombine(self, cortical_bridge_fn=None) -> Dict[str, object]:
        return self.episodic.rem_recombine(cortical_bridge_fn=cortical_bridge_fn)

    def sleep_cycle(self, cortical_write=None, *, adenosine: float = 0.0,
                    ach: float = 0.2, rem: bool = True,
                    cortical_bridge_fn=None,
                    swr_adenosine_threshold: float = SWR_ADENOSINE_THRESHOLD,
                    swr_ach_max: float = SWR_ACH_MAX,
                    language_replay_write=None, transition_policy: str = "legacy",
                    transition_report=None) -> Dict[str, object]:
        """Точка врезки сна дуальной системы (делегирует живому episodic core)."""
        return self.episodic.sleep_cycle(
            cortical_write, adenosine=adenosine, ach=ach, rem=rem,
            cortical_bridge_fn=cortical_bridge_fn,
            swr_adenosine_threshold=swr_adenosine_threshold,
            swr_ach_max=swr_ach_max,
            language_replay_write=language_replay_write,
            transition_policy=transition_policy, transition_report=transition_report)

    def neurogenesis(self, novelty_level: float = 0.5, cortisol: float = 0.2,
                     bdnf: float = 0.35) -> int:
        return self.episodic.neurogenesis(novelty_level, cortisol, bdnf)

    def contextual_replay(self, cue_modality: str = "temporal_sequence",
                          seed_concepts: Optional[List[str]] = None,
                          query_ec: Optional[torch.Tensor] = None) -> Dict[str, object]:
        """Оживлённый маршрутизатор реплея VSA-DHT (F#15/F#19/F#21).

        `query_ec` — код запроса (EC): без него маршрутизация идёт только по сидам,
        а метрики извлечения честно возвращают `None` (измерять нечего).
        """
        query_codes = (self.episodic.modality_codes(query_ec, track_usage=False)
                       if query_ec is not None else None)
        return self.episodic.vsa_dht.route_contextual_replay(
            cue_modality=cue_modality, seed_concepts=seed_concepts,
            query_slot_codes=query_codes)

    def report(self) -> Dict[str, object]:
        dht = self.episodic.vsa_dht
        return {
            "tick_n": self.tick_n,
            "episodes": len(self.episodic.episodes),
            "ca3_stored": self.episodic.n_stored,
            "vsa_episodes": len(dht.episodes_vsa),
            "vsa_capacity": dht.total_capacity(),
            "concept_cells_active": int((self.episodic.concept_salience > 0.2).sum().item()),
            "semantic_bridges": int((self.episodic.w_semantic_graph > 0.05).sum().item()),
            "compositional_traces": len(self.indexer.compositional_traces),
            "theta_mode": self.theta.mode,
            "theta_cycle_steps": self.theta.cycle_steps,
            "theta_gate_blocks": int(self.theta_gate_blocks),
            "theta_recalls": int(self.theta_recalls),
        }

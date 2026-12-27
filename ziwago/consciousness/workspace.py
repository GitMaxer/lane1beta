"""Глобальное рабочее пространство (§II.4.1): Modern Hopfield Network.

Слоты K=4 (Cowan 2001) — когерентные пакеты информации d_GW.
Ignition: нелинейная фазовая транзиция (Dehaene & Changeux 2011):
  A = σ(γ_ign·(S - S_th)),  S = метрика внимания кандидата
  [NE]↑ опускает порог: s_th_eff = s_th·(0.75 − 0.25·[NE]) ⇒ резче транзиция
  (ignition выше на тех же кандидатах).

Извлечение (Ramsauer et al. 2021):
  ξ_new = 0.75·ξ + 0.25·h(ξ),  h(ξ) = X·softmax(β_GW·Xᵀξ) — шаг к аттрактору
  R(ξ; X) = ‖ξ − h_X(ξ)‖² — локальный fixed-point residual для фиксированной
          матрицы ключей X. Шаг принимается только если этот residual не вырос.
          Это не доказывает сходимость общей петли или сохранение различий слотов.

Бродкаст: чтение K-слотов всеми зонами (дешёвое чтение).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple

import torch

from ..config import WorkspaceCfg


@dataclass
class GWOut:
    broadcast: torch.Tensor      # [d_gw] суммарное текущее содержание доступных слотов
    content: List[torch.Tensor]  # неизменяемые снимки активных строк слотов
    ignition: float              # A ∈ [0,1] глобальная синхронизация
    winner_zone: int             # legacy name: index in the supplied candidate list
    energy: float                # сумма residual активных слотов относительно финальной матрицы
    coherence_weights: Optional[List[float]] = None  # effective content/coherence scores per candidate
    slot_activations: List[float] = field(default_factory=list)      # A_i слотов, по которым пишутся слоты
    slot_energy_traces: List[List[float]] = field(default_factory=list)  # энергии по шагам, на слот
    # Номера слотов, которым соответствуют трейсы выше. Без них индексы
    # «сдвинуты»: слоты с gate <= 1e-3 пропускаются, и по трейсу нельзя
    # было сказать, какому слоту принадлежит энергия.
    slot_energy_trace_slots: List[int] = field(default_factory=list)


class GlobalWorkspace:
    """Симфоническое Рабочее Пространство (Ziwago-Prime v4, Узел 2):
    Параллельная таламо-кортикальная интеграция через Modern Hopfield резонанс
    и фазовую когерентность LFP (Communication-Through-Coherence, Fries 2015)
    без подавления слабых сигналов."""

    ENERGY_HISTORY_LIMIT = 1024

    def __init__(self, cfg: WorkspaceCfg):
        self.cfg = cfg
        self.x = torch.zeros(cfg.n_slots, cfg.d_gw)   # слоты-партитуры зон
        self.gate = torch.zeros(cfg.n_slots)          # резонансный вес каждого потока
        self.ignition = 0.0
        self.last_coherence: List[float] = []
        self.energy_hist: List[float] = []            # bounded diagnostic window, not persistent learning state
        self.telemetry: dict = {
            "energy": 0.0,
            "energy_consumer_connected": False,
            "energy_consumer_points": [],
            "energy_consumer_reason": "diagnostic_only_no_approved_consumer_contract",
        }

    def _append_energy(self, energy: float) -> None:
        self.energy_hist.append(float(energy))
        if len(self.energy_hist) > self.ENERGY_HISTORY_LIMIT:
            del self.energy_hist[:-self.ENERGY_HISTORY_LIMIT]

    def _telemetry(self) -> dict:
        tel = getattr(self, "telemetry", None)
        if not isinstance(tel, dict):
            tel = {
                "energy": 0.0,
                "energy_consumer_connected": False,
                "energy_consumer_points": [],
                "energy_consumer_reason": "diagnostic_only_no_approved_consumer_contract",
            }
            self.telemetry = tel
        else:
            tel.setdefault("energy_consumer_connected", False)
            tel.setdefault("energy_consumer_points", [])
            tel.setdefault(
                "energy_consumer_reason",
                "diagnostic_only_no_approved_consumer_contract",
            )
        return tel

    # ------------------------------------------------------------------
    def compete(self, candidates: List[torch.Tensor],
                ne: float,
                lfp_phases: Optional[List[float]] = None,
                beta_boost: float = 0.0) -> GWOut:
        """Интегрирует параллельные потоки от всех зон (SENS, ASSOC, PFC, CA1)
        в общий broadcast. Кандидаты адресуются текущей позицией; сигналы после
        capacity не записываются и не влияют на конкуренцию сохранённых слотов."""
        c = self.cfg

        try:
            ne_value = float(ne)
            beta_boost_value = float(beta_boost)
            beta_base = float(c.beta_gw)
            gamma_ign = float(c.gamma_ign)
            s_th = float(c.s_th)
            decay = float(c.decay)
            d_gw_raw = c.d_gw
            n_slots_raw = c.n_slots
            retrieval_steps_raw = c.retrieval_steps
            d_gw = int(d_gw_raw)
            n_slots = int(n_slots_raw)
            retrieval_steps = int(retrieval_steps_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("workspace configuration and scalar inputs must be numeric") from exc
        if not all(math.isfinite(v) for v in
                   (ne_value, beta_boost_value, beta_base, gamma_ign, s_th, decay)):
            raise ValueError("workspace scalar inputs and configuration must be finite")
        if d_gw <= 0 or n_slots <= 0 or retrieval_steps < 0:
            raise ValueError("workspace dimensions must be positive and retrieval_steps nonnegative")
        if (isinstance(d_gw_raw, bool) or d_gw != d_gw_raw
                or isinstance(n_slots_raw, bool) or n_slots != n_slots_raw
                or isinstance(retrieval_steps_raw, bool)
                or retrieval_steps != retrieval_steps_raw):
            raise ValueError("workspace dimensions and retrieval_steps must be integers")
        if not 0.0 <= decay <= 1.0 or gamma_ign < 0.0:
            raise ValueError("workspace decay must be in [0, 1] and gamma_ign nonnegative")
        if tuple(self.x.shape) != (n_slots, d_gw) or tuple(self.gate.shape) != (n_slots,):
            raise ValueError("workspace runtime state shape does not match configured slots/dimension")
        beta = (beta_base + beta_boost_value) * (1.0 + 0.5 * ne_value)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("effective beta_gw must be finite and positive")

        phases = None
        if lfp_phases is not None:
            if len(lfp_phases) != len(candidates):
                raise ValueError("lfp_phases must contain one phase per candidate")
            try:
                phases = [float(phase) for phase in lfp_phases]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("lfp_phases must be finite numeric values") from exc
            if not all(math.isfinite(phase) for phase in phases):
                raise ValueError("lfp_phases must be finite")

        if not candidates:
            self.x = self.x * decay
            self.gate = self.gate * decay
            self.ignition = 0.0
            self.last_coherence = []
            self._append_energy(0.0)      # вызов compete без кандидатов тоже в истории
            self._telemetry()["energy"] = 0.0
            return GWOut(torch.zeros(d_gw, device=self.x.device, dtype=self.x.dtype),
                         [], 0.0, -1, 0.0, [])

        first = candidates[0]
        device = first.device if torch.is_tensor(first) else self.x.device
        candidate_vectors = []
        for candidate in candidates:
            raw = torch.as_tensor(candidate, device=device).detach().flatten()
            if raw.is_complex():
                raise ValueError("workspace candidates must be real-valued")
            if raw.numel() == 0 or not bool(torch.isfinite(raw).all()):
                raise ValueError("workspace candidates must be nonempty and finite")
            vector = raw.to(dtype=torch.float32)
            if not bool(torch.isfinite(vector).all()):
                raise ValueError("workspace candidates must remain finite in float32")
            vector = vector[:d_gw]
            candidate_vectors.append(torch.nn.functional.pad(vector, (0, d_gw - vector.numel())))

        stack = torch.stack(candidate_vectors)
        phase_tensor = (None if phases is None else
                        torch.tensor(phases, dtype=stack.dtype, device=stack.device))
        if phase_tensor is not None and not bool(torch.isfinite(phase_tensor).all()):
            raise ValueError("lfp_phases must remain finite in float32")
        # All arguments and candidate values have been validated before moving
        # the persistent state to another device/dtype.
        self.x = self.x.to(device=device, dtype=torch.float32)
        self.gate = self.gate.to(device=device, dtype=torch.float32)
        n_cand = stack.shape[0]

        # 1. Preserve candidate direction for content matching. Only the first
        # K candidates can own slots, so later candidates cannot change the
        # coherence field used to score those K candidates.
        raw_norms = stack.norm(dim=1, keepdim=True).clamp(min=1e-6)
        has_signal = (raw_norms.squeeze(1) > 1e-4).float()
        stack_normed = (stack / raw_norms) * has_signal.unsqueeze(1)
        # Finite FP32 components can still overflow their L2 norm. Such a
        # candidate has a valid direction, not a zero vector with positive
        # ignition. Scale only overflowing rows; normal rows keep their exact
        # established arithmetic.
        overflow = ~torch.isfinite(raw_norms.squeeze(1))
        if bool(overflow.any()):
            large = stack[overflow]
            scaled = large / large.abs().amax(dim=1, keepdim=True)
            stack_normed[overflow] = scaled / scaled.norm(dim=1, keepdim=True)

        n_admitted = min(n_cand, n_slots)
        admitted_valid = has_signal[:n_admitted].bool()
        if bool(admitted_valid.any()):
            mean_field = stack_normed[:n_admitted][admitted_valid].mean(dim=0, keepdim=True)
        else:
            mean_field = torch.zeros((1, d_gw), dtype=stack.dtype, device=stack.device)
        cos_coh = torch.nn.functional.cosine_similarity(
            stack_normed, mean_field.expand_as(stack_normed), dim=1).clamp(min=0.0)
        if phase_tensor is not None:
            if bool(admitted_valid.any()):
                admitted_phases = phase_tensor[:n_admitted][admitted_valid]
                mean_cos = torch.cos(admitted_phases).mean()
                mean_sin = torch.sin(admitted_phases).mean()
                concentration = torch.sqrt(mean_cos.square() + mean_sin.square()).clamp(0.0, 1.0)
                mean_phi = torch.atan2(mean_sin, mean_cos)
                # Circular, 2π-invariant phase agreement. When the population
                # has no resultant phase vector, phase is uninformative (0.5).
                plv = 0.5 + 0.5 * concentration * torch.cos(phase_tensor - mean_phi)
            else:
                plv = torch.full((n_cand,), 0.5, dtype=stack.dtype, device=stack.device)
            coh_gain = (0.55 + 0.45 * cos_coh) * (0.65 + 0.35 * plv)
        else:
            coh_gain = 0.65 + 0.35 * cos_coh

        scores = has_signal * coh_gain
        self.last_coherence = [round(float(v), 4) for v in scores.tolist()]

        # An all-zero candidate batch has the same state lifecycle as an absent
        # input batch: decay once, do not write a zero pattern or retrieve stale
        # slots into a new broadcast.
        if not bool(admitted_valid.any()):
            self.x = self.x * decay
            self.gate = self.gate * decay
            self.ignition = 0.0
            self._append_energy(0.0)
            self._telemetry()["energy"] = 0.0
            zeros = [0.0] * n_admitted
            # Receipts own their lists, never the persistent coherence owner.
            return GWOut(torch.zeros(d_gw, device=self.x.device, dtype=self.x.dtype),
                         [], 0.0, -1, 0.0, list(self.last_coherence),
                         slot_activations=zeros)

        # 2. Soft activation. Existing gate floor and signal normalization are
        # retained; absolute evidence reliability still needs calibration.
        # [NE]↑ ⇒ порог ниже ⇒ резче транзиция и выше ignition на тех же кандидатах.
        s_th_eff = s_th * (0.75 - 0.25 * ne_value)
        a_raw = torch.sigmoid(gamma_ign * 0.5 * (scores - s_th_eff)) * has_signal
        a = torch.maximum(a_raw, 0.25 * coh_gain * has_signal)
        # ignition и winner_zone — строго по тем активациям, которыми пишутся слоты.
        slot_acts = [float(v) for v in a[:n_admitted]]
        self.ignition = max(slot_acts) if slot_acts else 0.0
        lead_zone = (int(max(range(len(slot_acts)), key=lambda i: slot_acts[i]))
                     if slot_acts and self.ignition > 0.5 else -1)

        # 3. Decay every slot once, including sources absent from this call.
        # Valid candidates then update only their positionally assigned slots.
        self.x = self.x * decay
        self.gate = self.gate * decay
        for i in range(n_admitted):
            if not bool(has_signal[i]):
                continue
            alpha_slot = float(max(0.25, a[i].item()))
            self.x[i] = (1.0 - alpha_slot) * self.x[i] + alpha_slot * stack_normed[i]
            self.gate[i] = max(float(self.gate[i]), float(a[i].item()))

        # 4. Retrieve all active queries against one immutable key matrix.
        # Inactive rows are neither queries nor softmax keys.
        active_slots = torch.nonzero(self.gate > 1e-3, as_tuple=False).flatten()
        memory_keys = self.x.index_select(0, active_slots).clone()

        def _hopfield_residual(xi_: torch.Tensor, keys: torch.Tensor) -> float:
            h_ = keys.t() @ torch.softmax(beta * (keys @ xi_), dim=0)
            return float(((xi_ - h_) ** 2).sum())

        slot_energy_traces: List[List[float]] = []
        slot_energy_trace_slots: List[int] = []
        retrieved_slots: List[Tuple[int, torch.Tensor]] = []
        for s_tensor in active_slots:
            s = int(s_tensor)
            xi = self.x[s].clone()
            trace = [_hopfield_residual(xi, memory_keys)]
            for _ in range(retrieval_steps):
                logits = beta * (memory_keys @ xi)
                xi_harm = memory_keys.t() @ torch.softmax(logits, dim=0)
                xi_new = 0.75 * xi + 0.25 * xi_harm
                e_new = _hopfield_residual(xi_new, memory_keys)
                if e_new > trace[-1] + 1e-12:   # энергия возросла ⇒ останов итераций
                    break
                xi = xi_new
                trace.append(e_new)
            retrieved_slots.append((s, xi))
            slot_energy_traces.append(trace)
            slot_energy_trace_slots.append(s)

        for s, xi in retrieved_slots:
            self.x[s] = xi

        # Report residuals of the final memory state, not a sum of traces
        # measured against successively mutated key matrices.
        final_keys = self.x.index_select(0, active_slots).clone()
        energy = float(sum(_hopfield_residual(self.x[int(s)], final_keys)
                           for s in active_slots))
        self._append_energy(energy)
        self._telemetry()["energy"] = energy

        # 5. Broadcast includes only currently accessible slots. Tiny decayed
        # gates excluded from both retrieval and content cannot leak here.
        active_gate = torch.where(self.gate > 1e-3, self.gate, torch.zeros_like(self.gate))
        broadcast = (self.x * active_gate.unsqueeze(1)).sum(0)
        return GWOut(broadcast=broadcast,
                     content=[self.x[i].clone() for i in range(n_slots)
                              if self.gate[i] > 1e-3],
                     ignition=self.ignition, winner_zone=lead_zone,
                     energy=energy, coherence_weights=list(self.last_coherence),
                     slot_activations=slot_acts,
                     slot_energy_traces=slot_energy_traces,
                     slot_energy_trace_slots=slot_energy_trace_slots)

"""Схема внимания AST (§II.4.3): внутренняя модель внимания системы.

AST строит контроллер, отвечающий: «что сейчас в фокусе, с какой силой,
насколько это точно и почему». Схема — не само внимание, а модель для
нисходящего контроля (Graziano 2013).

Состояние: current_focus (какой модуль), probability (вероятностное
распределение внимания), priority (КОНКУРЕНТНЫЙ приоритет ��0..1]),
expected_accuracy, reason (триггер: novelty/error/drive/mixed/baseline), prediction.
Обучение: L_schema = MSE(pred, фактический фокус) + MSE(prob, факт. ошибка).
Выход: конкурентный приоритет внимания → TRN (см. `ziwago/thalamus/trn.py`).

v22 — устранено «притворство» гейна:
  БЫЛО:  gain = softmax(logits) * alpha_ast(0.1) ≈ 0.02 на модуль, и TRN
         получал константный множитель (0.5 + 0.02) — приоритет внимания
         НЕ соревновался (см. `thalamus/trn.py`).
  СТАЛО: gain — конкурентный приоритет в [0,1]:
         * логиты нормируются по размаху (масштаб-инвариантно: форма
           профиля важнее абсолютного разброса весов),
         * softmax по нормированным логитам даёт резкий профиль
           (победитель ≈ 0.83 при margin=3.0),
         * rel = p / p_max  → победитель получает 1.0,
         * alpha_ast трактуется как БАЗОВОЕ открытие реле поисковым светом
           (floor): ни один сектор не закрывается полностью, но проигравшие
           получают ≈alpha_ast от максимума.
  Итог: выигрыш внимания доходит до TRN с правильным знаком (победитель
  открыт сильнее) и масштабом (0..1), а не как константа.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Dict, Optional

import torch

from ..config import AttentionSchemaCfg


@dataclass
class ASTOut:
    focus: int
    gain: torch.Tensor          # [n_modules] КОНКУРЕНТНЫЙ приоритет TRN (победитель = 1.0)
    expected_accuracy: float
    reason: str
    prediction: int          # legacy alias: runner-up in the current logits, not a temporal forecast
    report: Dict                # интроспекция
    probability: Optional[torch.Tensor] = None  # softmax-распределение (для отчёта/обучения)

    @property
    def runner_up(self) -> int:
        """Second-ranked current module; `prediction` is retained for compatibility."""
        return int(self.prediction)


class AttentionSchema:
    """Внутренняя схема внимания с предиктивным обучением."""

    MODULES = ["SENS", "ASSOC", "PFC", "HPC", "BG"]

    def __init__(self, cfg: AttentionSchemaCfg, seed: int = 0,
                 competition_margin: float = 3.0):
        self._validate_geometry(cfg)
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)
        self.w_pred = torch.randn(cfg.n_modules, cfg.d_schema,
                                  generator=g) * 0.1
        self.state = torch.zeros(cfg.d_schema)
        self.prob = torch.ones(cfg.n_modules) / max(1, cfg.n_modules)
        self.priority = torch.ones(cfg.n_modules)
        self.exp_acc = 0.5
        self.focus = 0
        self.reason = "baseline"
        # Резкость конкуренции: во сколько раз «логарифмический разрыв»
        # между лидером и аутсайдерами нормируется до softmax-профиля.
        self.competition_margin = float(competition_margin)
        if not math.isfinite(self.competition_margin) or self.competition_margin <= 0.0:
            raise ValueError("competition_margin must be finite and positive")

    @classmethod
    def _validate_geometry(cls, cfg):
        if (type(cfg.n_modules) is not int or not 2 <= cfg.n_modules <= len(cls.MODULES)
                or type(cfg.d_schema) is not int or cfg.d_schema <= 0):
            raise ValueError("AST requires 2..5 named modules and a positive integer schema width")

    # ------------------------------------------------------------------
    def _competitive_priority(self, logits: torch.Tensor) -> torch.Tensor:
        """Конкурентный приоритет внимания в [0,1].

        Логиты нормируются по размаху (масштаб-инвариантно), затем softmax
        задаёт резкий профиль, и победитель приводится к 1.0. Итог:
        winner = 1.0, проигравшие ≈ alpha_ast (базовое открытие)."""
        floor = float(min(max(self.cfg.alpha_ast, 0.0), 1.0))
        spread = float(logits.max() - logits.min())
        if not math.isfinite(spread):
            raise ValueError("AST logits spread must be finite")
        if spread > 1e-6:
            scaled = (logits - logits.min()) / spread * self.competition_margin
        else:
            # No evidence favors a module: leave every relay at the baseline floor.
            return torch.full_like(logits, floor)
        p = torch.softmax(scaled, dim=0)
        rel = p / p.max().clamp(min=1e-8)
        return floor + (1.0 - floor) * rel

    # ------------------------------------------------------------------
    def step(self, novelty: float, error: float, drive: float,
             actual_gain: float, actual_focus: Optional[int] = None,
             learn: bool = True) -> ASTOut:
        c = self.cfg
        self._validate_geometry(c)
        if tuple(self.w_pred.shape) != (c.n_modules, c.d_schema) or tuple(self.state.shape) != (c.d_schema,):
            raise ValueError("AST state shape does not match configured geometry")
        novelty, error, drive, actual_gain = map(
            float, (novelty, error, drive, actual_gain))
        if not all(math.isfinite(v) for v in (novelty, error, drive, actual_gain)):
            raise ValueError("attention inputs must be finite.")
        actual_gain = min(1.0, max(0.0, actual_gain))
        # A target is supervision, never an input feature for predicting that
        # same target. Older runtimes stored actual_focus in state[4], which
        # leaked the label into the prediction. Clear that legacy coordinate.
        if actual_focus is not None:
            if isinstance(actual_focus, bool) or not isinstance(actual_focus, Integral):
                raise TypeError("actual_focus must be an integer module index")
            actual_focus = int(actual_focus)
            if actual_focus < 0 or actual_focus >= c.n_modules:
                raise ValueError("actual_focus is outside the configured modules.")
        feat = self.state.new_tensor([novelty, error, drive, actual_gain])
        feat = torch.nn.functional.pad(feat, (0, max(
            0, c.d_schema - feat.numel())))[:c.d_schema]
        # Stage derived fields before owning state is modified. Finite
        # input scalars alone do not ensure a representable native projection.
        next_state = 0.8 * self.state + 0.2 * feat
        if next_state.numel() > 4:
            next_state[4] = 0.0
        # Фокус: argmax модуля по схеме
        logits = self.w_pred @ next_state
        # topk tie order is unspecified and can report the focus itself as
        # runner-up when argmax uses a different tie order. One stable order
        # defines both positions (equal scores resolve by lower module ID).
        ranked = torch.argsort(logits, descending=True, stable=True)
        focus = int(ranked[0])
        prediction = int(ranked[1])
        # Причина фокуса: доминирующий признак
        reason_features = (novelty, error, drive)
        if max(reason_features) <= 1e-6:
            reason = "baseline"
        else:
            top_value = max(reason_features)
            leaders = [index for index, value in enumerate(reason_features)
                       if top_value - value <= 1e-6]
            reason = ("novelty", "error", "drive")[leaders[0]] \
                if len(leaders) == 1 else "mixed"
        # Вероятностное распределение внимания (для обучения) и КОНКУРЕНТНЫЙ
        # приоритет (для TRN) — разные величины, обе честно названы.
        prob = torch.softmax(logits, dim=0)
        priority = self._competitive_priority(logits)
        tgt = prob.new_zeros(c.n_modules)
        if actual_focus is not None:
            tgt[actual_focus] = 1.0
        next_weight = None
        next_accuracy = self.exp_acc
        # Reports already materialize these small vectors on the host. Read
        # each once rather than per element, and reuse those exact values for
        # finite admission (avoids redundant per-output device reductions).
        probability_values = prob.tolist()
        priority_values = priority.tolist()
        finite = torch.isfinite(next_state).all()
        if learn and actual_focus is not None:
            # L_schema: предсказание фокуса и гейна. Check the actual
            # represented learned value, not just the scalar learning rate.
            next_weight = self.w_pred + c.lr * torch.outer(tgt - prob, next_state)
            finite = finite & torch.isfinite(next_weight).all()
            next_accuracy = min(1.0, max(
                0.0, self.exp_acc + c.lr * (actual_gain - self.exp_acc)))
        if (not all(math.isfinite(v) for v in probability_values + priority_values)
                or not math.isfinite(next_accuracy) or not bool(finite)):
            raise ValueError("AST derived state, priority, probability or weights must be finite")
        report = {
            "attention_state": {
                "current_focus": self.MODULES[focus],
                "gain": [round(g, 3) for g in priority_values],
                "attention_probability": [round(p, 3) for p in probability_values],
                "expected_accuracy": round(next_accuracy, 3),
                "reason": reason,
                "schema_loss": float((tgt - prob).pow(2).mean())
                             if learn and actual_focus is not None else 0.0,
                "supervision_available": actual_focus is not None,
                "runner_up": prediction,
                "prediction": self.MODULES[prediction],
            }
        }
        # Preserve the accepted weight tensor and its single in-place
        # version increment. Rejected derived arithmetic never reaches here.
        if next_weight is not None:
            self.w_pred.copy_(next_weight)
        self.state = next_state
        self.focus = focus
        self.prediction = prediction
        self.reason = reason
        self.prob = prob
        self.priority = priority
        self.exp_acc = next_accuracy
        return ASTOut(focus=self.focus,
                      gain=self.priority,
                      expected_accuracy=self.exp_acc,
                      reason=self.reason, prediction=self.prediction,
                      report=report,
                      probability=self.prob)

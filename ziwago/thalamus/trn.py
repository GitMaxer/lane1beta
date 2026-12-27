"""Таламическая ретикулярная ядро TRN (§II.1.3).

Секторный GABA-шлюз: каждый сектор TRN контролирует свой релейный канал.
Управление:
  L6-кортикоталамический — выбор «что пропустить»;
  PFC/AST — нисходящий приоритет внимания (searchlight, Crick 1984);
  латеральное торможение WTM между секторами.

Активность сектора складывается из сенсорной коллатерали и high-pass L6;
только L6 задаёт собственный DC-baseline. Затем гейт сектора вычисляется
произведением:

    r_k = EMA(clamp(sensory_k + clamp(L6_k − 0.5·l6_dc_k, 0, 1), 0, 1))
    g_k = r_k · g_AST,k · max(0, 1 − lateral_inh_k)

    sensory_drive — необязательная афферентная коллатераль сенсорного входа;
                    участвует в активности TRN, но не попадает в `l6_dc`;
    r_k           — после EMA корректируется электротонически через `elec_sync`
                    (`g_elec * (osc @ w_elec.t() - osc)`);
    g_AST,k       — ПРОФИЛЬ приоритета: clamp(ast_k,0,∞) / max_j clamp(ast_j,0,∞);
                    нормировка на максимум делает гейт инвариантным к общему
                    масштабу (удвоение всего вектора не меняет g_k);
                    ast_priority=None или нулевой профиль ⇒ g_AST,k = 1;
    lateral_inh_k — Σ_j w_lat[k,j] · r_j (ГАМК-торможение соседей).

g_AST ≤ 1, r ≤ 1, lateral_inh ≥ 0 ⇒ gate ∈ [0, 1].
Итоговый гейт FO: Π g_k.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


class TRN:
    """Ретикулярное ядро: посекторный GABA-гейт + Mexican-hat торможение
    + электротонический синцитий (щелевые контакты) + AC-фильтр L6 (Genesis)."""

    def __init__(self, n_sectors: int):
        self.n = n_sectors
        # Checkpoint marker for the meaning of l6_dc. Legacy v1 stored the
        # combined sensory+L6 drive; v2 stores only the L6 source.
        self.l6_dc_semantics_version = 2
        self.act = torch.zeros(n_sectors)      # активность секторов r
        self.l6_dc = torch.zeros(n_sectors)    # медленное среднее L6 (DC-уровень)
        self.elec_dc = torch.zeros(n_sectors)  # медленное среднее r для gap-junctions
        idx = torch.arange(n_sectors).float()
        dist = (idx[:, None] - idx[None, :]).abs()
        dist = torch.minimum(dist, n_sectors - dist)
        # Латеральное ГАМК-торможение внутри TRN
        w_lat = torch.exp(-0.5 * (dist / 1.2) ** 2) * 0.3
        w_lat.fill_diagonal_(0.0)
        self.w_lat = w_lat
        # Электротонические щелевые контакты (нормированная диффузия соседей)
        w_elec = torch.exp(-0.5 * (dist / 1.0) ** 2)
        w_elec.fill_diagonal_(0.0)
        self.w_elec = w_elec / w_elec.sum(dim=1, keepdim=True).clamp(min=1e-6)
        self.gate = torch.ones(n_sectors)      # выходной гейт на релей

    def step(self, l6_drive: torch.Tensor,
             ast_priority: Optional[torch.Tensor] = None,
             vigilance: float = 0.5, *,
             sensory_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the sector gate for separated L6 and sensory drives.

        ``l6_drive`` owns the slow DC estimate and its high-pass operation.
        ``sensory_drive`` is an optional thalamocortical collateral input to
        TRN activity; it must not contaminate the stored L6 baseline. Omitting
        it preserves the historical L6-only call contract.

        Возвращает gate [S]: 0=закрыт, 1=открыт."""
        # Validate sector geometry and finite evidence before moving or
        # overwriting recurrent state. One malformed vector must not poison
        # the slow L6 baseline and every subsequent relay gate.
        for name, value in (("l6_drive", l6_drive), ("sensory_drive", sensory_drive),
                            ("ast_priority", ast_priority)):
            if value is None and name != "l6_drive":
                continue
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != (self.n,)
                    or value.is_complex() or not bool(torch.isfinite(value).all())):
                raise ValueError(f"{name} must be a finite real vector of width {self.n}")
        if not math.isfinite(float(vigilance)):
            raise ValueError("vigilance must be finite")
        # Sensory input owns the device for this transition. The integrated
        # driver may retain its feedback buffer on CPU while the cortex is on
        # CUDA; move state before any arithmetic so both routes stay aligned.
        device = (sensory_drive.device if isinstance(sensory_drive, torch.Tensor)
                  else l6_drive.device)
        l6_drive = l6_drive.to(device=device)
        if ast_priority is not None:
            ast_priority = ast_priority.to(device=device)
        # Prepare recurrent candidates locally. A finite but incompatible
        # input dtype or corrupt connection owner must not partially publish
        # the slow L6 filter, activity, or electrical state.
        act, l6_dc, elec_dc, w_lat, w_elec, _gate = (
            getattr(self, name).to(device=device)
            for name in ("act", "l6_dc", "elec_dc", "w_lat", "w_elec", "gate"))
        l6_raw = l6_drive.clamp(0.0, 1.0)
        sensory_raw = (torch.zeros_like(l6_raw) if sensory_drive is None
                       else sensory_drive.to(device=device).abs().clamp(0.0, 1.0))
        # High-pass only the cortical feedback source. Sensory collateral
        # activity can drive TRN, but it does not rewrite the L6 DC baseline.
        l6_dc = 0.995 * l6_dc + 0.005 * l6_raw
        l6_ac = (l6_raw - 0.5 * l6_dc).clamp(0.0, 1.0)
        x = (sensory_raw + l6_ac).clamp(0.0, 1.0)
        act = act * 0.85 + x * 0.15
        lateral = act @ w_lat
        elec_dc = 0.99 * elec_dc + 0.01 * act
        osc = act - elec_dc
        v = max(0.0, float(vigilance))
        # Avoid squaring a finite but huge physiological command. The
        # reciprocal expression has the same limit and cannot overflow.
        if v > 0.25 * math.sqrt(float.fromhex("0x1.fffffffffffffp+1023")):
            inv = (0.25 / v) ** 2
            g_elec = 0.4 * inv / (1.0 + inv)
        else:
            g_elec = 0.4 / (1.0 + (v / 0.25) ** 2)
        elec_sync = g_elec * (osc @ w_elec.t() - osc)
        act = (act + 0.1 * elec_sync).clamp(0.0, 1.0)
        if ast_priority is None:
            g_ast = torch.ones_like(act)
        else:
            a = ast_priority.clamp(min=0.0)
            peak = a.max()
            # The priority profile is relative, not an absolute gain. A tiny
            # but representable positive peak still carries an ordered spatial
            # pattern: only an exactly zero (or entirely negative) profile is
            # neutral. Since 0 <= a <= peak, normalization is bounded even when
            # the peak is small. Ordinary profiles keep their original path.
            g_ast = a / peak if float(peak) > 0.0 else torch.ones_like(a)
        gate = (act * g_ast * (1.0 - lateral).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        if not bool(torch.isfinite(torch.stack((act, l6_dc, elec_dc, gate, lateral))).all()):
            raise ValueError("nonfinite TRN recurrent candidate")
        self.act, self.l6_dc, self.elec_dc, self.w_lat, self.w_elec, self.gate = (
            act, l6_dc, elec_dc, w_lat, w_elec, gate)
        return self.gate

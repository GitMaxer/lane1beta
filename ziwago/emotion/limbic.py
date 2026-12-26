"""Лимбический Контур (Ziwago-Prime v4, Узел 3): Гипоталамус + Амигдала (BLA / CeA).

Реализует «горячую» гомеостатическую валентность и эмоциональную оценку опыта:
  1. Гипоталамус (Интероцептивный Драйв-Контроллер):
     Отслеживает 3 фундаментальных биологических дефицита (потребности):
       - D_energy  = max(0, θ_ATP - E_ATP)        — энергетический голод / усталость;
       - D_safety  = max(0, F(t) - F_comfort)     — потребность в порядке и безопасности;
       - D_novelty = max(0, θ_boredom - Surprise) — потребность в новизне (скука!).
  2. Комплекс Амигдалы (Двухпутевая схема Леду — LeDoux 1996):
     - Быстрый таламический путь («Low Road»: ThalamusFO → BLA, 1 мс, грубая оценка);
     - Точный кортикальный путь («High Road»: PFC/ASSOC → BLA, контекстная оценка + регуляция vmPFC);
     - Две конкурирующие спайковые популяции в BLA с одношаговой пластичностью (Flash-LTP):
         * A+ (Appetitive / Награда / Облегчение): активируется при снижении F(t) и утолении драйвов;
         * A- (Aversive / Угроза / Боль / Кризис): активируется при резком скачке F(t) или дефиците АТФ.
     - Центральное ядро (CeA) выдаёт:
         * Валентность V_val = r(A+) - r(A-) ∈ [-1, +1] (знак: к цели vs избегание);
         * Возбуждение S_arousal = r(A+) + r(A-) ∈ [0, 1] (сила эмоционального штампа памяти).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch


@dataclass
class LimbicOut:
    valence: float          # V_val ∈ [-1, +1]: >0 награда/облегчение, <0 угроза/ошибка
    arousal: float          # S_arousal ∈ [0, 1]: интенсивность эмоции (Flash-LTP гейт)
    d_energy: float         # дефицит АТФ (усталость)
    d_safety: float         # дефицит предсказуемости (тревога/хаос)
    d_novelty: float        # дефицит новизны (скука → драйвер Active Inference!)
    appetitive: float       # активность популяции A+
    aversive: float         # активность популяции A-
    flash_ltp_gain: float   # множитель пластичности от эмоционального возбуждения


class LimbicSystem:
    """Гипоталамус + Базолатеральная/Центральная Амигдала (BLA/CeA)."""

    def __init__(self, input_dim: int, pfc_dim: int, n_bla: int = 16,
                 seed: int = 0):
        self.input_dim = input_dim
        self.pfc_dim = pfc_dim
        self.n_bla = n_bla
        g = torch.Generator().manual_seed(seed)
        # Быстрый путь (Low Road: Thalamus → BLA A+ / A-)
        self.w_low_pos = torch.rand(n_bla, input_dim, generator=g) * (0.25 / math.sqrt(max(1, input_dim)))
        self.w_low_neg = torch.rand(n_bla, input_dim, generator=g) * (0.25 / math.sqrt(max(1, input_dim)))
        # Медленный кортикальный путь (High Road: PFC → BLA + ингибиторный контроль vmPFC)
        self.w_high_pos = torch.rand(n_bla, pfc_dim, generator=g) * (0.25 / math.sqrt(max(1, pfc_dim)))
        self.w_vmpfc_inh = torch.rand(n_bla, pfc_dim, generator=g) * (0.30 / math.sqrt(max(1, pfc_dim)))

        self.r_pos = torch.zeros(n_bla)
        self.r_neg = torch.zeros(n_bla)
        self.fe_ema: float = 0.25
        self.surprise_ema: float = 0.25
        self.xt_prev: Optional[torch.Tensor] = None
        self.monotony_ema: float = 0.0
        self.last_out: Optional[LimbicOut] = None

    def reset_state(self) -> None:
        self.r_pos.zero_()
        self.r_neg.zero_()
        self.fe_ema = 0.25
        self.surprise_ema = 0.25
        self.xt_prev = None
        self.monotony_ema = 0.0
        self.last_out = None

    def step(self, x_thal: torch.Tensor, s_pfc: torch.Tensor,
             free_energy: float, intrinsic_rpe: float,
             atp_mean: float, ext_reward: float = 0.0,
             learn: bool = True,
             learning_context: Optional[torch.Tensor] = None) -> LimbicOut:
        """Один шаг лимбической оценки и эмоционального кондиционирования."""
        for name, value in (("free_energy", free_energy), ("intrinsic_rpe", intrinsic_rpe),
                            ("atp_mean", atp_mean), ("ext_reward", ext_reward)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")

        def feature(name, value, width):
            if (not isinstance(value, torch.Tensor) or value.ndim not in (1, 2)
                    or value.numel() == 0 or value.is_complex()):
                raise ValueError(f"{name} must be a nonempty real feature tensor")
            vector = value.detach().float()
            vector = vector.mean(0) if vector.ndim == 2 else vector
            if not bool(torch.isfinite(vector).all()):
                raise ValueError(f"{name} must be finite")
            if vector.numel() != width:
                vector = torch.nn.functional.pad(
                    vector, (0, max(0, width - vector.numel())))[:width]
            return vector

        xt = feature("x_thal", x_thal, self.input_dim)
        sp = feature("s_pfc", s_pfc, self.pfc_dim)
        learning_xt = xt if learning_context is None else feature(
            "learning_context", learning_context, self.input_dim)

        def unit(vector):
            # Preserve the ordinary FP32 expression exactly. Only the finite
            # vector / overflowed norm case requires rescaling.
            norm = vector.norm()
            if bool(torch.isfinite(norm)):
                return vector / norm.clamp(min=1e-6)
            scaled = vector / vector.abs().max()
            return scaled / scaled.norm()

        xt_norm = unit(xt)
        sp_norm = unit(sp)
        learning_xt_norm = xt_norm if learning_xt is xt else unit(learning_xt)

        # --- 1. Гипоталамус: вычисление 3 гомеостатических драйвов ---
        d_energy = max(0.0, min(1.0, (0.75 - float(atp_mean)) * 2.0))
        fe_jump = max(0.0, float(free_energy) - self.fe_ema - 0.15)
        self.fe_ema = 0.85 * self.fe_ema + 0.15 * float(free_energy)
        d_safety = max(0.0, min(1.0, fe_jump * 2.5 + max(0.0, float(free_energy) - 1.40)))

        # Сенсорное однообразие (монотонность): если входной кадр xt повторяется ("the the the"),
        # косинусное сходство с прошлым кадром ≈ 1.0 → скука D_novelty стремительно растёт!
        if self.xt_prev is not None and float(xt.norm()) > 1e-5 and float(self.xt_prev.norm()) > 1e-5:
            current, previous = xt, self.xt_prev
            # Cosine's denominator also overflows even if both input frames
            # are finite. Preserve the direction rather than reporting novelty
            # for repeated large inputs.
            if not (math.isfinite(float(xt.norm())) and
                    math.isfinite(float(self.xt_prev.norm()))):
                current, previous = xt_norm, unit(self.xt_prev)
            sim_prev = float(torch.nn.functional.cosine_similarity(
                current.unsqueeze(0), previous.unsqueeze(0)).item())
            is_repeat = max(0.0, (sim_prev - 0.85) / 0.15)
        else:
            is_repeat = 0.0
        self.xt_prev = xt.clone()
        self.monotony_ema = 0.65 * self.monotony_ema + 0.35 * is_repeat

        inst_surp = abs(float(intrinsic_rpe)) + fe_jump
        self.surprise_ema = 0.90 * self.surprise_ema + 0.10 * inst_surp
        low_surp_boredom = max(0.0, (0.15 - self.surprise_ema) * 5.0)
        d_novelty = max(0.0, min(1.0, (low_surp_boredom + 0.85 * self.monotony_ema) * (1.0 - d_energy)))

        # --- 2. Амигдала (BLA): быстрый таламический + кортикальный пути ---
        # Activity is evaluated on the current relay. In the integrated
        # organism the reward/error is one cortical tick old, so its plastic
        # association can explicitly use the matching prior sensory frame.
        # Standalone callers retain the historical current-frame behavior.
        us_pos = max(0.0, float(ext_reward)) + max(0.0, float(intrinsic_rpe)) * 0.8
        us_neg = max(0.0, -float(ext_reward)) + d_safety * 0.7 + d_energy * 0.6

        drive_pos = 0.45 * (xt_norm @ self.w_low_pos.t()) + 0.35 * (sp_norm @ self.w_high_pos.t()) + us_pos
        # Быстрый таламический путь Леду (Low Road CS+): если стимул уже был кондиционирован
        # как угроза (w_low_neg > w_low_pos), Амигдала мгновенно зажигает A- даже до удара током!
        raw_pos = xt_norm @ self.w_low_pos.t()
        raw_neg = xt_norm @ self.w_low_neg.t()
        cs_threat = (raw_neg - raw_pos).clamp(min=0.0)
        # vmPFC + базовый тонус безопасности гасят ложную тревогу в отсутствие угрозы (us_neg и cs_threat)
        threat_present = min(1.0, us_neg * 2.0 + float(cs_threat.mean().item()) * 1.5)
        vmpfc_brake = (sp_norm @ self.w_vmpfc_inh.t()).clamp(min=0.0) + 0.30 * (1.0 - threat_present)
        drive_neg = (
            0.55 * raw_neg.clamp(min=0.0) * (0.45 + 0.55 * threat_present)
            + 0.75 * cs_threat
            + us_neg * 1.4
            - 0.45 * vmpfc_brake
        ).clamp(min=0.0)

        # Взаимное латеральное торможение между A+ и A- внутри BLA
        self.r_pos = (0.65 * self.r_pos + 0.35 * torch.tanh(drive_pos - 0.25 * self.r_neg.mean())).clamp(0.0, 1.0)
        self.r_neg = (0.65 * self.r_neg + 0.35 * torch.tanh(drive_neg - 0.25 * self.r_pos.mean())).clamp(0.0, 1.0)

        app = float(self.r_pos.mean().item())
        av = float(self.r_neg.mean().item())
        valence = max(-1.0, min(1.0, app - av))
        arousal = max(0.0, min(1.0, app + av))

        # --- 3. One-Shot эмоциональное кондиционирование (Flash-LTP в BLA с оппонентным балансом) ---
        if learn and (us_pos > 0.05 or us_neg > 0.05):
            eta_emo = 0.14 * (1.0 + arousal)
            if us_pos > 0.05:
                r_p = self.r_pos.clamp(min=0.35)
                self.w_low_pos = (self.w_low_pos + eta_emo * us_pos * torch.outer(r_p, learning_xt_norm)).clamp(-1.5, 1.5)
                self.w_high_pos = (self.w_high_pos + eta_emo * us_pos * torch.outer(r_p, sp_norm)).clamp(-1.5, 1.5)
                self.w_low_neg = (self.w_low_neg - 0.50 * eta_emo * us_pos * torch.outer(r_p, learning_xt_norm)).clamp(-1.5, 1.5)
            if us_neg > 0.05:
                r_n = self.r_neg.clamp(min=0.35)
                self.w_low_neg = (self.w_low_neg + eta_emo * us_neg * torch.outer(r_n, learning_xt_norm)).clamp(-1.5, 1.5)
                self.w_low_pos = (self.w_low_pos - 0.60 * eta_emo * us_neg * torch.outer(r_n, learning_xt_norm)).clamp(-1.5, 1.5)

        flash_ltp_gain = 1.0 + 1.5 * arousal
        out = LimbicOut(
            valence=valence,
            arousal=arousal,
            d_energy=d_energy,
            d_safety=d_safety,
            d_novelty=d_novelty,
            appetitive=app,
            aversive=av,
            flash_ltp_gain=flash_ltp_gain,
        )
        self.last_out = out
        return out

"""Единый спайковый коннектом Ziwago: Mode A (GPU [B, T]) ≡ Mode B (живой поток B=1).

Архитектура:
  - Tied GPT-2 BPE embedding & readout (без 3.65–4.94 ГБ плотных дендритных банков).
  - Многозонная кора (`syntax_fast -> syntax_mid -> role_binding -> context_slow`).
  - В каждой зоне:
      1. Причинная дендритная линия задержки (`k=4`, ring buffer в Mode B).
      2. Апикальная хеббиевская быстрая память (`M_t = λ(ACh) * M_{t-1} + k_t ⊗ v_t`)
         с тета-фазовым кодированием порядка (RoPE) — O(1) память на токен в Mode B
         и параллельный GEMM в Mode A.
      3. Опциональный внешний апикальный ток от эпизодического `CA3`.
      4. 3-компартментный спайковый пул `PYR + PV + SST + ALIF + ATP/Ado`, передающий
         дальше ИСКЛЮЧИТЕЛЬНО дискретные спайки `s ∈ {-L..+L}` и их PSP.
      5. Нелинейное дендритное NMDA-плато (Poirazi/Mel: `SiLU(W_b s) * σ(W_a s) -> W_o`).
  - Локальная 3-факторная пластичность в Mode B (без автограда/BPTT) + цикл сна
    `NREM/SWR -> SWS -> REM`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ChemModulation, ConnectomeConfig, ZoneSpec
from .consolidation import consolidate_traces, cortical_current, teaching_current, resonance_gate
from .memory import ApicalCA3Memory
from .neurons import MultiCompartmentSpikingPool


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def _rope_cos_sin(positions: torch.Tensor, head_dim: int, base: float = 10000.0,
                  dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Тета-фазовое поворотное кодирование порядка (обеспечивает анти-мешок-слов)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / max(1, half)))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, half]
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., head_dim], cos/sin: [..., head_dim//2]."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat((out1, out2), dim=-1)


@dataclass
class ZoneState:
    delay_buf: torch.Tensor   # [B, k-1, D]
    hebb_mem: torch.Tensor    # [B, H, d_h, d_h]
    v_d: torch.Tensor         # [B, D]
    v_a: torch.Tensor         # [B, D]
    v_s: torch.Tensor         # [B, D]
    adapt: torch.Tensor       # [B, D]
    psp: torch.Tensor         # [B, D]
    atp: float = 1.0
    ado: float = 0.0
    rate_ema: float = 0.2

    def clone(self) -> "ZoneState":
        return ZoneState(
            delay_buf=self.delay_buf.clone(),
            hebb_mem=self.hebb_mem.clone(),
            v_d=self.v_d.clone(),
            v_a=self.v_a.clone(),
            v_s=self.v_s.clone(),
            adapt=self.adapt.clone(),
            psp=self.psp.clone(),
            atp=self.atp,
            ado=self.ado,
            rate_ema=self.rate_ema,
        )


@dataclass
class ConnectomeState:
    zones: List[ZoneState]
    step_idx: int = 0
    tick_idx: int = 0
    last_entropy: float = 0.0
    last_delib_ticks: int = 1
    chem: ChemModulation = field(default_factory=ChemModulation)
    last_feature: Optional[torch.Tensor] = None
    last_logits: Optional[torch.Tensor] = None
    last_spikes: List[torch.Tensor] = field(default_factory=list)
    ne_ema: float = -1.0

    def clone(self) -> "ConnectomeState":
        return ConnectomeState(
            zones=[z.clone() for z in self.zones],
            step_idx=self.step_idx,
            tick_idx=self.tick_idx,
            last_entropy=self.last_entropy,
            last_delib_ticks=self.last_delib_ticks,
            chem=self.chem.clamp(),
            last_feature=None if self.last_feature is None else self.last_feature.clone(),
            last_logits=None if self.last_logits is None else self.last_logits.clone(),
            last_spikes=[s.clone() for s in self.last_spikes],
            ne_ema=self.ne_ema,
        )


class CorticalZone(nn.Module):
    """Одна функциональная зона Единого спайкового коннектома."""

    def __init__(self, spec: ZoneSpec, cfg: ConnectomeConfig, zone_idx: int):
        super().__init__()
        self.spec = spec
        self.zone_idx = zone_idx
        self.sensory_residual = zone_idx == 0 and not cfg.spike_only
        d = cfg.d_model
        # Local synapses of the fast ON/OFF population. No bias, no raw token input.
        self.fresh_synapse = (
            nn.Parameter(torch.zeros(d, d)) if zone_idx == 0 and cfg.spike_only else None
        )
        h = cfg.n_heads
        if d % h != 0 or (d // h) % 2 != 0:
            raise ValueError(f"d_model={d} must be divisible by n_heads={h} with even head_dim")
        self.d_model = d
        self.n_heads = h
        self.head_dim = d // h
        self.kernel_size = int(cfg.dendritic_kernel)

        self.in_norm = RMSNorm(d)
        # Причинная дендритная линия задержки (аксонально-дендритные тапы t, t-1, ..., t-k+1)
        self.dend_delay_w = nn.Parameter(torch.zeros(d, self.kernel_size))
        with torch.no_grad():
            self.dend_delay_w[:, -1] = 1.0  # старт как тождественная передача

        # Базальный AMPA-вход
        self.basal_proj = nn.Linear(d, d, bias=False)

        # Апикальная хеббиевская быстрая память (CA3-подобный микроконтур внутри зоны)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.mem_out = nn.Linear(d, d, bias=False)
        # Погодовочные постоянные удержания памяти (быстрые у ранних зон, медленные у поздних)
        base_decay = 0.72 + 0.24 * (zone_idx / max(1, len(cfg.zones) - 1))
        init_logit = math.log(base_decay / (1.0 - base_decay))
        self.decay_logit = nn.Parameter(torch.linspace(init_logit - 0.8, init_logit + 0.8, h))
        self.ach_decay_gain = 0.65

        # Вход внешней эпизодической памяти CA3 в апикальные дендриты
        self.ca3_apical_proj = nn.Linear(d, d, bias=False) if spec.has_ca3_input else None
        if self.ca3_apical_proj is not None:
            nn.init.normal_(self.ca3_apical_proj.weight, std=0.02)

        # Мультикомпартментный спайковый пул (PYR + PV + SST + ALIF + ATP/Ado)
        self.pool = MultiCompartmentSpikingPool(
            d_model=d,
            tau_m_ms=spec.tau_m_ms,
            tau_a_ms=spec.tau_a_ms,
            tau_syn_ms=spec.tau_syn_ms,
            dt_ms=cfg.dt_ms,
            burst_levels=cfg.burst_levels,
            use_ternary_spikes=cfg.use_ternary_spikes,
            has_role_binding=spec.has_role_binding,
            surrogate_mode=cfg.surrogate_mode,
            surrogate_k=cfg.surrogate_k,
            mg_conc=cfg.mg_conc,
        )

        # Проекция дискретных спайков (PSP) обратно в корковую шину
        self.spike_out = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        # Дендритное NMDA-плато Poirazi–Mel (работает строго на спайковом PSP-выходе!)
        self.plateau_norm = RMSNorm(d)
        self.w_plateau_basal = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_plateau_apical = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_plateau_out = nn.Linear(cfg.d_ff, d, bias=False)

        # Локально-обучаемый онлайн-адаптер (для Mode B 3-факторной пластичности без BPTT)
        self.register_buffer("slow_norm_anchor", torch.tensor(0.0))
        self._rope_cache: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_rope_and_causal(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (length, str(device), dtype)
        hit = self._rope_cache.get(key)
        if hit is not None:
            return hit
        pos = torch.arange(length, device=device)
        cos, sin = _rope_cos_sin(pos, self.head_dim, dtype=dtype)
        cos = cos.view(1, 1, length, -1)
        sin = sin.view(1, 1, length, -1)
        diff = pos[:, None] - pos[None, :]
        causal = (diff >= 0).unsqueeze(0)
        safe_diff = diff.clamp(min=0).to(torch.float32).unsqueeze(0)
        val = (cos, sin, causal, safe_diff)
        if len(self._rope_cache) < 16:
            self._rope_cache[key] = val
        return val

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> ZoneState:
        return ZoneState(
            delay_buf=torch.zeros(batch_size, max(0, self.kernel_size - 1), self.d_model, device=device, dtype=dtype),
            hebb_mem=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=dtype),
            v_d=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            v_a=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            v_s=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            adapt=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            psp=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            atp=1.0,
            ado=0.0,
            rate_ema=0.2,
        )

    def _effective_decay(self, ach: float, dtype: torch.dtype) -> torch.Tensor:
        # Низкий ACh (вспомнить / сон) удерживает ассоциативную память чуть дольше;
        # высокий ACh (свежий фокус) быстрее обновляет след.
        ach_c = max(0.0, min(2.0, float(ach)))
        shifted = self.decay_logit + self.ach_decay_gain * (0.7 - ach_c)
        return torch.sigmoid(shifted).clamp(0.4, 0.995).to(dtype)

    def forward_sequence(
        self,
        x: torch.Tensor,
        *,
        chem: ChemModulation,
        ca3_apical: Optional[torch.Tensor] = None,
        collect_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Mode A: `[B, T, D]`. Возвращает `(x_next, spikes, stats)`."""
        B, T, D = x.shape
        device, dtype = x.device, x.dtype
        xn = self.in_norm(x)

        # 1. Причинная дендритная линия задержки (exact match с ring buffer в Mode B)
        if self.kernel_size > 1:
            x_t = xn.transpose(1, 2)  # [B, D, T]
            x_pad = F.pad(x_t, (self.kernel_size - 1, 0))
            xd = F.conv1d(x_pad, self.dend_delay_w.unsqueeze(1), groups=D).transpose(1, 2)
        else:
            xd = xn * self.dend_delay_w[:, 0]

        i_d = self.basal_proj(xd)

        # 2. Апикальная хеббиевская память (M_t = λ * M_{t-1} + k_t ⊗ v_t) с тета-фазой RoPE
        if self.spec.has_apical_memory:
            cos, sin, causal, safe_diff = self._get_rope_and_causal(T, device, dtype)

            q = self.q_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            # Нормализация в float32 исключает underflow eps в BF16 и всплески grad_norm
            qn = F.normalize(q.float(), dim=-1, eps=1e-5).to(dtype)
            kn = F.normalize(k.float(), dim=-1, eps=1e-5).to(dtype)
            q = _apply_rope(qn, cos, sin)
            k = _apply_rope(kn, cos, sin)

            decay = self._effective_decay(chem.ach, torch.float32)  # [H]
            mask = torch.where(
                causal,
                decay.view(self.n_heads, 1, 1) ** safe_diff,
                torch.zeros_like(safe_diff),
            ).to(dtype)  # [H, T, T]

            scores = torch.matmul(q, k.transpose(-1, -2)) * mask.unsqueeze(0)  # [B, H, T, T]
            mem_out = torch.matmul(scores, v)  # [B, H, T, d_h]
            i_a = self.mem_out(mem_out.transpose(1, 2).contiguous().view(B, T, D))
        else:
            i_a = torch.zeros_like(i_d)

        if self.ca3_apical_proj is not None and ca3_apical is not None:
            i_a = i_a + self.ca3_apical_proj(ca3_apical.to(i_a))

        # 3. 3-компартментные нейроны -> ТОЛЬКО дискретные спайки s и их PSP проходят дальше!
        psp_out, spikes, stats = self.pool.forward_sequence(
            i_d, i_a,
            ach=chem.ach, ne=chem.ne,
            atp=chem.atp_for(self.zone_idx),
            ado=chem.ado_for(self.zone_idx),
            collect_stats=collect_stats,
        )
        # Спроектированный спайковый сигнал зоны
        h_spk = self.drop(self.spike_out(psp_out))

        # 4. Дендритное NMDA-плато строго поверх спайкового выхода зоны (zero float bypass!)
        pn = self.plateau_norm(h_spk)
        plateau = F.silu(self.w_plateau_basal(pn)) * torch.sigmoid(self.w_plateau_apical(pn))
        h_plat = self.drop(self.w_plateau_out(plateau))

        out = self._transmit(x, spikes, h_spk, h_plat)
        return out, spikes, stats

    def _transmit(self, x, spikes, h_spk, h_plat):
        # Only the first input is continuous sensory drive. Subsequent residuals
        # contain PSPs and their dendritic transforms, including earlier zones.
        if self.zone_idx == 0 and not self.sensory_residual:
            return F.linear(spikes, self.fresh_synapse) + h_spk + h_plat
        return x + h_spk + h_plat

    def step_live(
        self,
        x_t: torch.Tensor,
        state: ZoneState,
        pos_idx: int,
        *,
        chem: ChemModulation,
        use_chem_metabolism: bool = False,
        ca3_apical: Optional[torch.Tensor] = None,
        update_memory: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, ZoneState]:
        """Mode B: одиночный потоковый шаг `[B, D]`. Математически равен `forward_sequence`."""
        B, D = x_t.shape
        device, dtype = x_t.device, x_t.dtype
        xn = self.in_norm(x_t)

        # 1. Точное кольцо дендритной задержки
        if self.kernel_size > 1:
            window = torch.cat((state.delay_buf, xn.unsqueeze(1)), dim=1)  # [B, k, D]
            xd = (window * self.dend_delay_w.transpose(0, 1).unsqueeze(0)).sum(dim=1)
            new_delay = window[:, 1:, :]
        else:
            xd = xn * self.dend_delay_w[:, 0]
            new_delay = state.delay_buf

        i_d = self.basal_proj(xd)

        # 2. Точный рекуррентный шаг апикальной хеббиевской матрицы памяти M_t
        if self.spec.has_apical_memory:
            pos = torch.tensor([pos_idx], device=device)
            cos, sin = _rope_cos_sin(pos, self.head_dim, dtype=dtype)  # [1, half]
            cos = cos.view(1, 1, -1)
            sin = sin.view(1, 1, -1)

            q = self.q_proj(xn).view(B, self.n_heads, self.head_dim)
            k = self.k_proj(xn).view(B, self.n_heads, self.head_dim)
            v = self.v_proj(xn).view(B, self.n_heads, self.head_dim)

            qn = F.normalize(q.float(), dim=-1, eps=1e-5).to(dtype)
            kn = F.normalize(k.float(), dim=-1, eps=1e-5).to(dtype)
            q = _apply_rope(qn, cos, sin)
            k = _apply_rope(kn, cos, sin)

            decay = self._effective_decay(chem.ach, dtype).view(1, self.n_heads, 1, 1)
            outer = v.unsqueeze(-1) * k.unsqueeze(-2)  # [B, H, d_v, d_k]
            if update_memory:
                new_mem = decay * state.hebb_mem + outer
            else:
                new_mem = state.hebb_mem
            mem_out = torch.matmul(new_mem, q.unsqueeze(-1)).squeeze(-1)  # [B, H, d_v]
            i_a = self.mem_out(mem_out.contiguous().view(B, D))
        else:
            new_mem = state.hebb_mem
            i_a = torch.zeros_like(i_d)

        if self.ca3_apical_proj is not None and ca3_apical is not None:
            i_a = i_a + self.ca3_apical_proj(ca3_apical.to(i_a))

        # 3. 3-компартментный шаг
        z_atp = chem.atp_for(self.zone_idx) if use_chem_metabolism else state.atp
        z_ado = chem.ado_for(self.zone_idx) if use_chem_metabolism else state.ado
        psp_out, spikes, (v_d, v_a, v_s, adapt, psp_int) = self.pool.step_live(
            i_d, i_a,
            state.v_d, state.v_a, state.v_s, state.adapt, state.psp,
            ach=chem.ach, ne=chem.ne,
            atp=z_atp,
            ado=z_ado,
        )
        h_spk = self.spike_out(psp_out)
        pn = self.plateau_norm(h_spk)
        plateau = F.silu(self.w_plateau_basal(pn)) * torch.sigmoid(self.w_plateau_apical(pn))
        h_plat = self.w_plateau_out(plateau)
        out = self._transmit(x_t, spikes, h_spk, h_plat)

        new_state = ZoneState(
            delay_buf=new_delay,
            hebb_mem=new_mem,
            v_d=v_d,
            v_a=v_a,
            v_s=v_s,
            adapt=adapt,
            psp=psp_int,
            atp=state.atp,
            ado=state.ado,
            rate_ema=state.rate_ema,
        )
        return out, spikes, new_state


class SpikingConnectome(nn.Module):
    """Единый трассируемый спайковый коннектом Ziwago (Mode A ≡ Mode B)."""

    FORMAT = "ziwago-connectome-1"

    def __init__(self, cfg: ConnectomeConfig):
        super().__init__()
        if not cfg.zones:
            raise ValueError("A connectome needs a sensory cortical zone")
        self.cfg = cfg
        self.zone_specs = cfg.zone_specs()
        d = cfg.d_model

        # Единый связанный (tied) словарь BPE — ~77 МБ FP32 вместо 3.65–4.94 ГБ дендритных банков
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.emb_norm = RMSNorm(d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.zones = nn.ModuleList(
            [CorticalZone(spec, cfg, idx) for idx, spec in enumerate(self.zone_specs)]
        )
        self.out_norm = RMSNorm(d)
        if cfg.tie_embeddings:
            self.lm_head: Optional[nn.Linear] = None
        else:
            self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
        self.out_bias = nn.Parameter(torch.zeros(cfg.vocab_size))

        # Локально-пластичный низкоранговый корковый адаптер для Mode B (3-факторный DA-кредит без BPTT)
        r = cfg.plastic_rank
        self.spike_key_dim = len(self.zone_specs) * d
        self.plastic_a = nn.Parameter(torch.zeros(self.spike_key_dim if cfg.spike_only else d, r), requires_grad=False)
        self.plastic_b = nn.Parameter(torch.zeros(r, d), requires_grad=False)
        self.register_buffer("plastic_delta_w", torch.zeros(0))  # sparse/compact mode via dict

        # Медленная и быстрая память в живом режиме (не попадает в автоград)
        # Ключ DG/CA3 — разреженный дискретный спайковый растр всех зон [n_zones * d_model]
        self.ca3 = ApicalCA3Memory(
            d, max_episodes=cfg.ca3_max_episodes,
            min_resonance=cfg.ca3_min_resonance, key_dim=self.spike_key_dim,
        )
        # Разреженные DG-синапсы (быстрая однократная память, не смешивающая X и Z / AB и BA):
        # каждая запись: {"key": unit float32 [spike_key_dim], "weights": {token_id: float}, "salience": float}
        # Никаких строк и шаблонов! Только косинусный NMDA-гейт над дискретным спайковым растром.
        self._dg_synapses: List[Dict[str, Any]] = []
        self._dg_threshold: float = 0.960
        self._dg_sat: float = 0.975
        self._dg_max_synapses: int = 8192
        self._online_token_deltas: Dict[int, torch.Tensor] = {}  # slow sparse per-token plastic delta
        self._online_token_rms: Dict[int, float] = {}
        self._sleep_stats: Dict[str, Any] = {"cycles": 0, "swr_replayed": 0, "sws_transferred": 0}

    def migrate_spike_only(self) -> None:
        """One-way, explicit migration. Old raster keys cannot follow a new circuit."""
        if self.cfg.spike_only:
            return
        if (self._dg_synapses or self._online_token_deltas or len(self.ca3)
                or self.plastic_a.any() or self.plastic_b.any()):
            raise ValueError("Migrate a base checkpoint without live memories or cortical adaptations")
        self.cfg = replace(self.cfg, spike_only=True)
        self.zones[0].sensory_residual = False
        self.zones[0].fresh_synapse = nn.Parameter(torch.zeros_like(self.zones[0].spike_out.weight))
        self.plastic_a = nn.Parameter(self.plastic_a.new_zeros(self.spike_key_dim, self.cfg.plastic_rank),
                                      requires_grad=False)

    @torch.no_grad()
    def reserve_cortical_rank(self, rank: int) -> None:
        """Explicitly provision SWS capacity without replacing learned axes.

        Bounded by the actual presynaptic population. Only the two locally
        learned tensors grow. The optimizer and tied vocabulary are untouched.
        """
        old = self.plastic_b.shape[0]
        if not self.cfg.spike_only or not old <= rank <= self.spike_key_dim:
            raise ValueError(f"Expected spike-only cortical rank in [{old}, {self.spike_key_dim}]")
        if rank == old:
            return
        a = F.pad(self.plastic_a, (0, rank - old))
        b = F.pad(self.plastic_b, (0, 0, 0, rank - old))
        self.plastic_a = nn.Parameter(a, requires_grad=False)
        self.plastic_b = nn.Parameter(b, requires_grad=False)
        self.cfg = replace(self.cfg, plastic_rank=rank)

    def topology_manifest(self) -> Dict[str, Any]:
        """Явная карта зон, типов клеток, постоянных времени и рёбер коннектома."""
        edges = []
        prev = "sensory_bpe"
        for z in self.zone_specs:
            edges.append({"from": prev, "to": z.name, "channel":
                          "sensory_drive" if prev == "sensory_bpe" else "basal_spikes_psp"})
            if z.has_apical_memory:
                edges.append({"from": z.name, "to": z.name, "channel": "apical_hebbian_memory"})
            if z.has_ca3_input:
                edges.append({"from": "ca3_episodic", "to": z.name, "channel": "apical_nmda"})
            prev = z.name
        if self.cfg.spike_only:
            edges.extend([
                {"from": prev, "to": "cortical_association", "channel": "event_features"},
                {"from": "DG", "to": "cortical_association", "channel": "fast_current_and_sws_credit"},
            ])
            prev = "cortical_association"
        else:
            edges.append({"from": "sensory_bpe", "to": prev, "channel": "legacy_continuous_skip"})
        edges.append({"from": prev, "to": "readout_tied_bpe", "channel": "motor_projection"})
        return {
            "format": self.FORMAT,
            "d_model": self.cfg.d_model,
            "vocab_size": self.cfg.vocab_size,
            "tie_embeddings": self.cfg.tie_embeddings,
            "spike_only": self.cfg.spike_only,
            "cortical_rank": self.cfg.plastic_rank,
            "burst_levels": self.cfg.burst_levels,
            "use_ternary_spikes": self.cfg.use_ternary_spikes,
            "total_params": sum(p.numel() for p in self.parameters()),
            "zones": [z.to_dict() for z in self.zone_specs],
            "cell_types": ["PYR_3comp_ALIF", "PV_divisive", "SST_apical_gate"],
            "edges": edges,
        }

    @staticmethod
    def _spike_raster_key(spikes_list: Sequence[torch.Tensor]) -> torch.Tensor:
        """Объединяет дискретные спайки всех корковых зон в единый DG/CA3-ключ `[Z*D]`."""
        return torch.cat([s[0].detach().float().cpu() for s in spikes_list], dim=0)

    def _dg_logit_bias(self, spike_key: torch.Tensor, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Разреженный NMDA-резонанс от дискретных спайков к быстрому синаптическому банку.

        Не возвращает текст и не использует шаблоны: только взвешенная сумма
        синаптических поправок `ReLU((cos(s, k) - θ) / (1 - θ))² * w_i`.
        """
        if not self._dg_synapses:
            return None
        q = F.normalize(spike_key.detach().float().cpu(), dim=0)
        if q.norm() == 0:
            return None
        keys = torch.stack([entry["key"] for entry in self._dg_synapses], dim=0)  # [M, K]
        sims = keys @ q  # [M]
        th = self._dg_threshold
        sat = float(getattr(self, "_dg_sat", 1.0))
        gates = ((sims - th) / max(1e-6, sat - th)).clamp(0.0, 1.0).pow(2)
        active = (gates > 0).nonzero().flatten().tolist()
        if not active:
            return None
        bias = torch.zeros(self.cfg.vocab_size, device=device, dtype=torch.float32)
        for idx in active:
            g = float(gates[idx].item())
            for tid, w_val in self._dg_synapses[idx]["weights"].items():
                bias[tid] = bias[tid] + g * float(w_val)
        return bias.to(dtype)

    @staticmethod
    def _ne_readout_gain(ne: float) -> float:
        """Адаптивный gain голубого пятна (LC-NE, Aston-Jones & Cohen 2005).

        При нейтральном `ne=0.3` строго равен `1.0`. При высоком `NE`
        обостряет выбор (exploitation / ниже энтропия), при низком — смягчает (exploration).
        """
        ne_c = max(0.0, min(2.0, float(ne)))
        return max(0.75, min(1.40, 1.0 + 0.16 * (ne_c - 0.3)))

    def _project_logits(
        self,
        h: torch.Tensor,
        *,
        ne: float = 0.3,
        include_plastic: bool = True,
        spike_keys: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        w = self.tok_emb.weight if self.lm_head is None else self.lm_head.weight
        ne_gain = self._ne_readout_gain(ne)
        if self.cfg.spike_only:
            if include_plastic and self._online_token_deltas:
                # Effective motor synapses for this step, never mutate tied input embeddings.
                idx = torch.tensor(list(self._online_token_deltas), device=w.device)
                w = torch.index_add(w, 0, idx, torch.stack(list(self._online_token_deltas.values())).to(w))
            return F.linear(h, w, self.out_bias) * ne_gain
        # Exact compatibility path for unconverted checkpoints.
        logits = F.linear(h, w, self.out_bias)
        if abs(ne_gain - 1.0) > 1e-6:
            logits = logits * ne_gain
        if include_plastic and self._online_token_deltas:
            h_flat = h.reshape(-1, self.cfg.d_model).float()
            for tid, delta in self._online_token_deltas.items():
                d_vec = delta.to(device=h_flat.device, dtype=torch.float32)
                logits[..., tid] = logits[..., tid] + (h_flat @ d_vec).view(logits[..., tid].shape).to(logits.dtype)
        if include_plastic and self._dg_synapses and spike_keys is not None:
            if logits.ndim == 2:
                bias = self._dg_logit_bias(spike_keys[0], logits.device, logits.dtype)
                if bias is not None:
                    logits[0] = logits[0] + bias
            else:
                for t_idx, sk in enumerate(spike_keys):
                    bias = self._dg_logit_bias(sk, logits.device, logits.dtype)
                    if bias is not None:
                        logits[:, t_idx] = logits[:, t_idx] + bias
        return logits

    def _association(self, h: torch.Tensor, spikes: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """One cortical representation, followed by one motor projection.

        DG resonance replaces the corresponding slow current during recall.
        No second vote for an association already consolidated in SWS.
        """
        if not self.cfg.spike_only:
            return h + (h @ self.plastic_a) @ self.plastic_b, None
        events = torch.cat(list(spikes), dim=-1)
        slow, gate = cortical_current(events, self.plastic_a, self.plastic_b, self._dg_threshold, self._dg_sat)
        if not self._dg_synapses or (self.training and h.ndim == 3):
            return h + slow.to(h.dtype), gate
        motor = self.tok_emb.weight if self.lm_head is None else self.lm_head.weight
        q = events.detach().float().reshape(-1, self.spike_key_dim)
        keys = torch.stack([e["key"] for e in self._dg_synapses])
        flat = slow.reshape(-1, self.cfg.d_model).clone()
        currents = {}
        for start in range(0, len(q), 128):
            scores = F.normalize(q[start:start + 128].cpu(), dim=-1) @ keys.T
            gates = resonance_gate(scores, self._dg_threshold, self._dg_sat)
            # DG k-WTA: only resonances within half of the peak gate may vote,
            # so a slightly-off neighbour cannot cancel the winner's tokens.
            peak = gates.max(dim=1, keepdim=True).values
            gates = torch.where(gates >= 0.5 * peak, gates, torch.zeros_like(gates))
            for row in gates.any(dim=1).nonzero().flatten().tolist():
                active = gates[row].nonzero().flatten().tolist()
                for i in active:
                    if i not in currents:
                        currents[i] = teaching_current(self._dg_synapses[i]["weights"], motor)
                weights = gates[row, active].to(h.device)
                current = weights @ torch.stack([currents[i] for i in active])
                mass = weights.sum()
                flat[start + row] = flat[start + row] * (1 - mass).clamp_min(0) + current / mass.clamp_min(1)
        return h + flat.reshape_as(h), gate

    def forward_sequence(
        self,
        input_ids: torch.Tensor,
        *,
        chem: Optional[ChemModulation] = None,
        ca3_apical: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        spike_sparsity_weight: float = 0.0,
        label_smoothing: float = 0.0,
        collect_stats: bool = True,
        capture_spikes: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """Mode A: параллельное обучение/оценка по `[B, T]` на GPU."""
        c = (chem or ChemModulation()).clamp()
        x = self.emb_norm(self.tok_emb(input_ids))
        zone_stats: Dict[str, Dict[str, float]] = {}
        total_abs = torch.zeros((), device=x.device, dtype=torch.float32)
        all_zone_spikes: List[torch.Tensor] = []
        need_zone_keys = self.cfg.spike_only or (
            not self.training and bool(self._dg_synapses) and x.size(0) == 1
        )
        for zone in self.zones:
            x, spk, st = zone.forward_sequence(x, chem=c, ca3_apical=ca3_apical, collect_stats=collect_stats)
            if capture_spikes:
                zone_stats.setdefault("_rasters", {})[zone.spec.name] = spk.detach()
            if need_zone_keys:
                all_zone_spikes.append(spk)
            if collect_stats:
                zone_stats[zone.spec.name] = {
                    "active_frac": float(st["spike_active_frac"].item()),
                    "mean_abs": float(st["spike_mean_abs"].item()),
                    "theta_mean": float(st["theta_mean"].item()),
                }
            if spike_sparsity_weight > 0.0:
                total_abs = total_abs + spk.abs().float().mean()

        h, cortical_gate = self._association(self.out_norm(x), all_zone_spikes)
        if collect_stats and cortical_gate is not None:
            zone_stats["_cortical_gate"] = {"active_frac": float((cortical_gate > 0).float().mean())}
        seq_keys = None
        if need_zone_keys and not self.cfg.spike_only:
            cat_spk = torch.cat([s[0].detach().float().cpu() for s in all_zone_spikes], dim=-1)  # [T, Z*D]
            seq_keys = [cat_spk[t] for t in range(cat_spk.size(0))]
        logits = self._project_logits(h, ne=c.ne, include_plastic=not self.training, spike_keys=seq_keys)

        loss = None
        if targets is not None:
            ce = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                label_smoothing=float(label_smoothing),
            )
            if spike_sparsity_weight > 0.0:
                met_loss = spike_sparsity_weight * (total_abs / len(self.zones))
                loss = ce + met_loss
            else:
                loss = ce
            if collect_stats:
                if label_smoothing > 0.0:
                    with torch.no_grad():
                        raw_ce = float(F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1)).item())
                    zone_stats["_ce_loss"] = {"value": raw_ce}
                else:
                    zone_stats["_ce_loss"] = {"value": float(ce.detach().item())}
        return logits, loss, zone_stats

    def init_state(
        self,
        batch_size: int = 1,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        chem: Optional[ChemModulation] = None,
    ) -> ConnectomeState:
        p = next(self.parameters())
        dev = device or p.device
        dt = dtype or p.dtype
        c = (chem or ChemModulation()).clamp()
        zones = [z.init_state(batch_size, dev, dt) for z in self.zones]
        for i, state in enumerate(zones):
            state.atp, state.ado = c.atp_for(i), c.ado_for(i)
        return ConnectomeState(zones=zones, chem=c)

    @torch.no_grad()
    def _run_zones_once(
        self,
        x0: torch.Tensor,
        state: ConnectomeState,
        pos_idx: int,
        *,
        chem: ChemModulation,
        use_chem_metabolism: bool = False,
        ca3_apical: Optional[torch.Tensor],
        update_memory: bool,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[ZoneState]]:
        x = x0
        spikes_list: List[torch.Tensor] = []
        new_zones: List[ZoneState] = []
        for zone, z_state in zip(self.zones, state.zones):
            x, spk, nz = zone.step_live(
                x, z_state, pos_idx,
                chem=chem, use_chem_metabolism=use_chem_metabolism,
                ca3_apical=ca3_apical, update_memory=update_memory,
            )
            spikes_list.append(spk)
            new_zones.append(nz)
        return x, spikes_list, new_zones

    @torch.no_grad()
    def step_live(
        self,
        token_id: int | torch.Tensor,
        state: ConnectomeState,
        *,
        chem: Optional[ChemModulation] = None,
        use_ca3: bool = False,
        ca3_override_vec: Optional[torch.Tensor] = None,
        allow_deliberation: bool = False,
        update_physiology: bool = False,
        update_homeostasis: bool = False,
        adaptive_ne: bool = False,
    ) -> Tuple[torch.Tensor, ConnectomeState, Dict[str, Any]]:
        """Mode B: потоковый шаг `B=1` (или произвольный B без 5-HT deliberation)."""
        p = next(self.parameters())
        device, dtype = p.device, p.dtype
        if isinstance(token_id, int):
            tid_t = torch.tensor([token_id], device=device, dtype=torch.long)
        else:
            tid_t = token_id.to(device=device, dtype=torch.long).reshape(-1)
        explicit_chem = chem is not None
        c = (chem if explicit_chem else state.chem).clamp()
        x0 = self.emb_norm(self.tok_emb(tid_t))

        # Извлечение эпизода CA3 -> строго апикальный дендритный ток!
        ca3_info: Dict[str, Any] = {"status": "disabled", "resonance": 0.0, "episode_id": None}
        ca3_vec: Optional[torch.Tensor] = None
        if ca3_override_vec is not None:
            ca3_vec = ca3_override_vec.to(device=device, dtype=dtype).reshape(1, -1)
            ca3_info = {"status": "external_override", "resonance": 1.0, "episode_id": None}
        elif use_ca3 and len(self.ca3) > 0:
            # Ключ запроса — разреженный дискретный спайковый растр предыдущего шага + текущий сенсор
            if state.last_spikes:
                q_ca3 = F.normalize(self._spike_raster_key(state.last_spikes), dim=0)
            else:
                q_ca3 = F.normalize(x0[0].float(), dim=0)
            rv, ca3_info = self.ca3.retrieve(q_ca3, device=device, dtype=dtype)
            if ca3_info["status"] == "recalled":
                ca3_vec = rv.unsqueeze(0)

        x, spikes_list, new_zones = self._run_zones_once(
            x0, state, state.step_idx, chem=c, use_chem_metabolism=explicit_chem,
            ca3_apical=ca3_vec, update_memory=True,
        )
        trace = self.out_norm(x)
        h, cortical_gate = self._association(trace, spikes_list)
        cur_sk = self._spike_raster_key(spikes_list) if self._dg_synapses and not self.cfg.spike_only else None
        logits = self._project_logits(h, ne=c.ne, include_plastic=True, spike_keys=[cur_sk] if cur_sk is not None else None)
        probs = F.softmax(logits[0].float(), dim=-1)
        entropy = float(-(probs * (probs.clamp(min=1e-12)).log()).sum().item())
        delib_ticks = 1

        # 5-HT: при высокой неопределённости (энтропии) организм тратит дополнительные
        # внутренние тики на рекуррентную стабилизацию и повторный запрос CA3 (без нового токена!)
        if allow_deliberation and c.ht > 0.05 and entropy > self.cfg.ht_entropy_threshold:
            extra_budget = min(
                self.cfg.max_delib_ticks - 1,
                int(round(c.ht * 1.5)),
            )
            cur_state = ConnectomeState(zones=new_zones, step_idx=state.step_idx, chem=c)
            for _ in range(max(0, extra_budget)):
                # Повторно подаём стабилизированный внутренний отклик без перезаписи быстрой памяти
                x_ref = 0.5 * x0 + 0.5 * h
                if use_ca3 and len(self.ca3) > 0 and ca3_override_vec is None:
                    q_ref = F.normalize(self._spike_raster_key(spikes_list), dim=0)
                    rv2, ca3_info2 = self.ca3.retrieve(q_ref, device=device, dtype=dtype)
                    if ca3_info2["status"] == "recalled":
                        ca3_vec = rv2.unsqueeze(0)
                        ca3_info = ca3_info2
                x, spk2, new_zones = self._run_zones_once(
                    x_ref, cur_state, state.step_idx, chem=c, use_chem_metabolism=explicit_chem,
                    ca3_apical=ca3_vec, update_memory=False,
                )
                spikes_list = spk2
                trace = self.out_norm(x)
                h, cortical_gate = self._association(trace, spikes_list)
                cur_sk = self._spike_raster_key(spikes_list) if self._dg_synapses and not self.cfg.spike_only else None
                logits = self._project_logits(h, ne=c.ne, include_plastic=True, spike_keys=[cur_sk] if cur_sk is not None else None)
                probs = F.softmax(logits[0].float(), dim=-1)
                entropy = float(-(probs * (probs.clamp(min=1e-12)).log()).sum().item())
                delib_ticks += 1
                cur_state = ConnectomeState(zones=new_zones, step_idx=state.step_idx, chem=c)
                if entropy <= self.cfg.ht_entropy_threshold * 0.85:
                    break

        # Физиология ATP/Ado и двунаправленный гомеостаз порогов
        zone_rates = []
        for idx, (zone, nz, spk) in enumerate(zip(self.zones, new_zones, spikes_list)):
            rate = float((spk != 0).float().mean().item())
            mean_abs = float(spk.abs().float().mean().item())
            zone_rates.append(rate)
            nz.rate_ema = 0.95 * nz.rate_ema + 0.05 * rate
            if update_physiology:
                burn = self.cfg.metabolic_cost_per_spike * mean_abs * delib_ticks
                ado_inc = self.cfg.ado_gain_per_spike * mean_abs * delib_ticks
                nz.atp = max(0.05, min(1.0, nz.atp + self.cfg.atp_recovery_rate * (1.0 - nz.atp) - burn))
                nz.ado = max(0.0, min(1.0, nz.ado + ado_inc * (1.0 - nz.ado) - self.cfg.ado_clearance_rate * nz.ado))
            if update_homeostasis:
                # Двунаправленный гомеостаз: тихая зона снижает порог, гиперактивная — повышает
                if nz.rate_ema < 0.08:
                    zone.pool.theta_base.add_(-0.004 * (0.08 - nz.rate_ema)).clamp_(0.05, 3.0)
                elif nz.rate_ema > 0.70:
                    zone.pool.theta_base.add_(0.004 * (nz.rate_ema - 0.70)).clamp_(0.05, 3.0)

        # Адаптивный тонический LC-NE: следующий NE = f(EMA предиктивной энтропии).
        # Причинно (только прошлое/текущее), оптимум Yerkes–Dodson в adaptive_ne_max.
        ne_next = c.ne
        ne_ema_next = state.ne_ema
        if adaptive_ne:
            ema_prev = state.ne_ema if state.ne_ema >= 0.0 else entropy
            ne_ema_next = float(self.cfg.adaptive_ne_ema) * ema_prev + (
                1.0 - float(self.cfg.adaptive_ne_ema)
            ) * entropy
            span = max(1e-6, float(self.cfg.adaptive_ne_entropy_hi) - float(self.cfg.adaptive_ne_entropy_lo))
            frac = max(0.0, min(1.0, (ne_ema_next - float(self.cfg.adaptive_ne_entropy_lo)) / span))
            ne_next = float(self.cfg.adaptive_ne_min) + (
                float(self.cfg.adaptive_ne_max) - float(self.cfg.adaptive_ne_min)
            ) * frac

        new_chem = ChemModulation(
            ach=c.ach,
            ne=ne_next,
            da_phasic=c.da_phasic,
            ht=c.ht,
            atp=sum(z.atp for z in new_zones) / len(new_zones),
            ado=sum(z.ado for z in new_zones) / len(new_zones),
            zone_atp=tuple(z.atp for z in new_zones),
            zone_ado=tuple(z.ado for z in new_zones),
        )
        next_state = ConnectomeState(
            zones=new_zones,
            step_idx=state.step_idx + 1,
            tick_idx=state.tick_idx + delib_ticks,
            last_entropy=entropy,
            last_delib_ticks=delib_ticks,
            chem=new_chem,
            last_feature=(trace if self.cfg.spike_only else h)[0].detach().clone(),
            last_logits=logits[0].detach().clone(),
            last_spikes=[s.detach().clone() for s in spikes_list],
            ne_ema=ne_ema_next,
        )
        info = {
            "entropy": entropy,
            "delib_ticks": delib_ticks,
            "ne_used": float(c.ne),
            "ne_next": float(ne_next),
            "ne_ema": float(ne_ema_next),
            "zone_spike_rates": {z.spec.name: r for z, r in zip(self.zones, zone_rates)},
            "zone_atp": [z.atp for z in new_zones],
            "zone_ado": [z.ado for z in new_zones],
            "ca3": ca3_info,
            "cortical_gate": None if cortical_gate is None else float(cortical_gate[0, 0]),
            "no_event": all(r == 0.0 for r in zone_rates),
        }
        return logits, next_state, info

    @torch.no_grad()
    def learn_online_token(
        self,
        state: ConnectomeState,
        target_id: int,
        *,
        lr: float = 0.08,
        da_phasic: Optional[float] = None,
        weight_decay: float = 1e-4,
        mode: str = "dg_fast",
        salience: float = 1.0,
        tagged: bool = True,
        replay_group: Optional[int] = None,
        paired_state: Optional[ConnectomeState] = None,
    ) -> Dict[str, float]:
        """Mode B: локальная 3-факторная пластичность БЕЗ автограда/BPTT.

        - `mode="dg_fast"` (по умолчанию для эпизодов): разреженный синапс на дискретном
          спайковом растре `[Z*D]` с NMDA-резонансом — не смешивает похожие вопросы
          (*protocol X* vs *protocol Z*, *Alice→Bob* vs *Bob→Alice*) и не забивает EOS.
        - `mode="slow_nlms"`: медленный NLMS-шаг `ΔW[:, k]` с точной нормировкой `‖h‖²`,
          не дающей сдвигам взрываться при `‖h‖ ≈ 24`.
        """
        if state.last_feature is None or state.last_logits is None:
            raise ValueError("Run step_live before learn_online_token")
        if paired_state is not None and (not self.cfg.spike_only or paired_state.step_idx != state.step_idx
                                         or len(paired_state.last_spikes) != len(self.zones)):
            raise ValueError("Paired replay requires a synchronous presynaptic event from every zone")
        h = state.last_feature.float()
        logits = state.last_logits.float()
        probs = F.softmax(logits, dim=-1)
        target_prob = float(probs[target_id].clamp(min=1e-12).item())
        loss = -math.log(target_prob)

        da = (1.0 - target_prob) if da_phasic is None else float(da_phasic)
        ne_gate = max(0.5, 1.0 + 0.5 * (state.chem.ne - 0.3))
        if da <= 0.0 or lr <= 0.0:
            return {"loss": loss, "updated": 0.0, "da_phasic": da}

        if mode == "dg_fast" and state.last_spikes:
            sk = F.normalize(self._spike_raster_key(state.last_spikes), dim=0)
            if sk.norm() == 0:
                return {"loss": loss, "updated": 0.0, "da_phasic": da, "skip_reason": 1.0}
            # Находим близкий уже существующий DG-аттрактор (или выделяем новый нейрон-синапс)
            best_idx, best_sim = -1, -1.0
            for idx, entry in enumerate(self._dg_synapses):
                sim = float(torch.dot(sk, entry["key"]))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx
            if best_idx >= 0 and best_sim >= float(self.cfg.dg_merge_threshold):
                entry = self._dg_synapses[best_idx]
                # Помеченный (tagged) аттрактор не перезаписывается непомеченным шумом —
                # и в событийном, и в legacy-режиме чтения DG (logit-bias).
                if entry.get("tagged") and not tagged:
                    return {"loss": loss, "updated": 0.0, "da_phasic": da,
                            "protected_dg_conflict": 1.0}
                if tagged:
                    entry["tagged"] = True
                entry["salience"] = max(float(entry.get("salience", 1.0)), float(salience))
                if tagged:
                    entry["replay_count"] = int(entry.get("replay_count", 0))
            else:
                if len(self._dg_synapses) >= self._dg_max_synapses:
                    # Вытесняем сперва непомеченный шум, затем наименее значимую запись
                    drop_i = min(
                        range(len(self._dg_synapses)),
                        key=lambda i: (
                            int(self._dg_synapses[i].get("tagged", False)),
                            float(self._dg_synapses[i].get("salience", 0.0)),
                            int(self._dg_synapses[i].get("replay_count", 0)),
                        ),
                    )
                    self._dg_synapses.pop(drop_i)
                entry = {
                    "key": sk,
                    "weights": {},
                    "salience": float(salience),
                    "tagged": bool(tagged),
                    "replay_count": 0,
                }
                self._dg_synapses.append(entry)
            paired_cosine = None
            if self.cfg.spike_only and tagged:
                # The discrete key itself is the cortical presynaptic trace. It
                # was observed before any target token or motor feedback.
                entry["cortical_trace"] = sk
                entry["replay_group"] = replay_group
                if paired_state is not None:
                    # The unit bisector maximises the lesser of the two cosines.
                    # The actual DG key, reward and number of updates stay fixed.
                    peer = F.normalize(self._spike_raster_key(paired_state.last_spikes), dim=0)
                    if peer.any():
                        paired_cosine = float(sk @ peer)
                        if paired_cosine > -1:
                            entry["cortical_trace"] = F.normalize(sk + peer, dim=0)
            # Signed three-factor credit. The event-only model projects it
            # into cortical space, the legacy model applied it to logits.
            # В обученном коннектоме разрыв редкого токена от top-1 ~ 10-14 nat.
            step_scale = 20.0 * float(lr) * da * ne_gate
            weights = entry["weights"]
            top_ids = logits.topk(min(6, logits.numel())).indices.tolist()
            for tid in set(top_ids) | {int(target_id)}:
                err = (1.0 if tid == target_id else 0.0) - float(probs[tid].item())
                w_new = weights.get(int(tid), 0.0) + step_scale * err
                w_new = max(-24.0, min(24.0, w_new))
                if abs(w_new) > 1e-4:
                    weights[int(tid)] = w_new
                else:
                    weights.pop(int(tid), None)
            # Scar interlock: a token strongly imprinted by ANOTHER key produces a
            # large opposite residue when the whitened current of its competitor
            # is formed (`black -16.22` cancels `purple 17.0` through G^-1` and
            # leaks to unrelated tokens). Only a tagged entry keeps negatives for
            # its own target; a strongly negative side weight is clipped so an
            # unrelated token cannot carry a rival scar into the projection.
            if tagged:
                own = int(target_id)
                for tid in [k for k, v in weights.items() if k != own and v < -8.0]:
                    weights[tid] = -8.0
            # Лёгкая медленная подстройка общих весов (NLMS, безопасная — ~0.05 от dg_fast)
            h_nlms = h / (h.norm().square() + 1e-4)
            slow_step = (0.05 * float(lr) * da * ne_gate) * h_nlms.cpu()
            prev_t = self._online_token_deltas.get(int(target_id))
            cur_t = slow_step if prev_t is None else prev_t * (1.0 - weight_decay) + slow_step
            cn = float(cur_t.norm().item())
            if cn > 0.35:
                cur_t = cur_t * (0.35 / cn)
            self._online_token_deltas[int(target_id)] = cur_t
            return {
                "loss": loss,
                "target_prob": target_prob,
                "da_phasic": da,
                "ne_gate": ne_gate,
                "updated": 1.0,
                "dg_synapses": float(len(self._dg_synapses)),
                "paired_cosine": paired_cosine,
                "active_plastic_tokens": float(len(self._online_token_deltas)),
            }

        # slow_nlms fallback
        eff_lr = float(lr) * da * ne_gate
        h_nlms = h / (h.norm().square() + 1e-4)
        top_ids = logits.topk(min(8, logits.numel())).indices.tolist()
        update_ids = set(top_ids) | {int(target_id)}
        total_delta = 0.0
        for tid in update_ids:
            err = (1.0 if tid == target_id else 0.0) - float(probs[tid].item())
            rms = 0.98 * self._online_token_rms.get(tid, 0.0) + 0.02 * (err * err)
            self._online_token_rms[tid] = rms
            step_vec = (eff_lr * err / (math.sqrt(rms) + 0.15)) * h_nlms
            prev = self._online_token_deltas.get(tid)
            cur = step_vec.cpu() if prev is None else prev * (1.0 - weight_decay) + step_vec.cpu()
            cn = float(cur.norm().item())
            if cn > 0.5:
                cur = cur * (0.5 / cn)
            self._online_token_deltas[tid] = cur
            total_delta += float(step_vec.norm().item())

        return {
            "loss": loss,
            "target_prob": target_prob,
            "da_phasic": da,
            "ne_gate": ne_gate,
            "updated": 1.0,
            "delta_norm": total_delta,
            "active_plastic_tokens": float(len(self._online_token_deltas)),
        }

    @torch.no_grad()
    def teach_episode_live(
        self,
        prompt_ids: Sequence[int],
        answer_ids: Sequence[int],
        *,
        source: str = "user_correction",
        text: str = "",
        answer_text: str = "",
        lr: float = 0.12,
        store_ca3: bool = True,
        salience: float = 1.0,
        tagged: bool = True,
        timestamp: int = 0,
        update_physiology: bool = False,
        paired_replay: bool = False,
    ) -> Dict[str, Any]:
        """Обучает организм одному факту в Mode B (локально, без BPTT) и записывает эпизод в CA3."""
        state = self.init_state(1)
        if paired_replay and not (self.cfg.spike_only and tagged):
            raise ValueError("Paired replay requires tagged spike-only learning")
        peer = self.init_state(1) if paired_replay else None
        paired_cosines = []
        prompt_list = list(prompt_ids)
        ans_list = list(answer_ids)
        if not prompt_list or not ans_list:
            raise ValueError("Both prompt_ids and answer_ids must be non-empty")

        for tid in prompt_list:
            _, state, _ = self.step_live(tid, state, use_ca3=False, update_physiology=update_physiology, update_homeostasis=False)
            if peer is not None:
                _, peer, _ = self.step_live(tid, peer, update_physiology=not update_physiology)

        key_vec = (
            self._spike_raster_key(state.last_spikes)
            if state.last_spikes
            else torch.zeros(self.spike_key_dim)
        )
        losses = []
        skips = {"no_event": 0, "protected_dg_conflict": 0, "no_credit": 0}
        group = int(self._sleep_stats.get("last_group", 0)) + 1
        self._sleep_stats["last_group"] = group
        target_seq = ans_list + ([self.cfg.eos_token_id] if ans_list[-1] != self.cfg.eos_token_id else [])
        for tid in target_seq:
            rec = self.learn_online_token(state, tid, lr=lr, mode="dg_fast", salience=salience,
                                          tagged=tagged, replay_group=group, paired_state=peer)
            if rec.get("paired_cosine") is not None:
                paired_cosines.append(rec["paired_cosine"])
            losses.append(rec["loss"])
            if not rec["updated"]:
                reason = "protected_dg_conflict" if rec.get("protected_dg_conflict") else (
                    "no_event" if rec.get("skip_reason") else "no_credit")
                skips[reason] += 1
            _, state, _ = self.step_live(tid, state, use_ca3=False, update_physiology=update_physiology, update_homeostasis=False)
            if peer is not None:
                _, peer, _ = self.step_live(tid, peer, update_physiology=not update_physiology)

        # Метаболическая цена усвоения эпизода (списываем после записи канонического DG-ключа)
        n_total = len(prompt_list) + len(target_seq)
        mean_rate = sum(z.rate_ema for z in state.zones) / max(1, len(state.zones))
        if not update_physiology:
            for nz in state.zones:
                burn = self.cfg.metabolic_cost_per_spike * mean_rate * n_total
                ado_inc = self.cfg.ado_gain_per_spike * mean_rate * n_total
                nz.atp = max(0.05, min(1.0, nz.atp + self.cfg.atp_recovery_rate * (1.0 - nz.atp) - burn))
                nz.ado = max(0.0, min(1.0, nz.ado + ado_inc * (1.0 - nz.ado) - self.cfg.ado_clearance_rate * nz.ado))
        final_atp = sum(z.atp for z in state.zones) / max(1, len(state.zones))
        final_ado = sum(z.ado for z in state.zones) / max(1, len(state.zones))

        ep_id = None
        if store_ca3:
            ctx_vec = state.last_feature.clone() if state.last_feature is not None else torch.zeros(self.cfg.d_model)
            ep = self.ca3.store(
                key_vec, ctx_vec,
                text=text, answer=answer_text, source=source,
                timestamp=timestamp, salience=salience, kind="observation",
            )
            ep_id = ep.episode_id

        return {
            "mean_loss": sum(losses) / len(losses),
            "tokens_attempted": len(target_seq),
            "peer_ticks": 0 if peer is None else peer.tick_idx,
            "paired_cosines": paired_cosines,
            "update_physiology": update_physiology,
            "tokens_taught": len(target_seq) - sum(skips.values()),
            "tokens_skipped": skips,
            "episode_id": ep_id,
            "final_atp": final_atp,
            "final_ado": final_ado,
        }

    @torch.no_grad()
    def sleep_consolidate(
        self,
        encode_fn,
        *,
        swr_ado_threshold: float = 0.05,
        current_ado: float = 0.3,
        replay_lr: Optional[float] = None,
        downscale: float = 0.96,
        sws_mode: str = "selective",
        noise_downscale: float = 0.45,
        prune_threshold: float = 0.35,
        max_replay_episodes: int = 64,
    ) -> Dict[str, Any]:
        """Физиологический цикл сна NREM/SWR → SWS → REM для Единого коннектома.

        - `sws_mode="selective"` (по умолчанию, SHY + SWR synaptic tagging):
          помеченные/значимые/воспроизведённые в SWR связи сохраняются без деградации
          (`scale=1.0`), а непомеченный слабый шум агрессивно ослабляется (`noise_downscale`)
          и вычищается (`< prune_threshold`).
        - `sws_mode="uniform"`: старое равномерное масштабирование всех весов на `downscale`.
        """
        if sws_mode not in ("selective", "uniform"):
            raise ValueError(f"Unknown sws_mode: {sws_mode!r}")
        if max_replay_episodes < 0:
            raise ValueError("Negative replay budget")
        if replay_lr is None:
            replay_lr = 1.0 if self.cfg.spike_only else 0.08
        report: Dict[str, Any] = {
            "sws_mode": sws_mode,
            "swr_replayed": 0,
            "swr_skipped_reason": None,
            "sws_transferred_tokens": 0,
            "sws_protected_synapses": 0,
            "rem_pairs": 0,
            "rem_facts_promoted": False,
        }
        eps = [e for e in self.ca3.episodes if e.kind != "dream" and e.text and e.answer]
        replayed_keys: List[torch.Tensor] = []
        replayed_ids = set()
        if self.cfg.spike_only:
            # A replay group is the set of actual pre-target events from a teaching
            # episode. No encode_fn, answer text or fresh DG labels are used.
            groups = {}
            for idx, entry in enumerate(self._dg_synapses):
                if entry.get("tagged") and entry.get("cortical_trace") is not None and entry["weights"]:
                    group = entry.get("replay_group")
                    groups.setdefault(group if group is not None else -idx-1, []).append(entry)
            selected_groups = []
            if not groups:
                report["swr_skipped_reason"] = "no_tagged_dg_traces"
            elif current_ado < swr_ado_threshold:
                report["swr_skipped_reason"] = "adenosine_below_threshold"
            elif not max_replay_episodes:
                report["swr_skipped_reason"] = "zero_replay_budget"
            elif replay_lr == 0:
                report["swr_skipped_reason"] = "zero_replay_gain"
            else:
                selected_groups = sorted(groups, key=lambda g: (
                    -max(e["salience"] for e in groups[g]),
                    min(e["replay_count"] for e in groups[g]), -g,
                ))[:max_replay_episodes]
            replay = [entry for group in selected_groups for entry in groups[group]]
            report.update(consolidate_traces(
                replay, self.tok_emb.weight if self.lm_head is None else self.lm_head.weight,
                self.plastic_a, self.plastic_b, gain=replay_lr, resonance=self._dg_threshold,
            ))
            replayed_ids = {id(entry) for entry in replay}
            report.update(swr_source="tagged_dg", swr_replayed=len(selected_groups),
                          swr_ineligible_traces=len(self._dg_synapses) - sum(map(len, groups.values())),
                          swr_trace_count=len(replay), swr_eligible_groups=len(groups))
        elif not eps:
            report["swr_skipped_reason"] = "no_episodes"
        elif current_ado < swr_ado_threshold:
            report["swr_skipped_reason"] = "adenosine_below_threshold"
        else:
            selected = sorted(eps, key=lambda e: (-e.salience, -e.timestamp))[:max_replay_episodes]
            nrem_chem = ChemModulation(ach=0.12, ne=0.15, ht=0.1, atp=0.9, ado=current_ado)
            awake_chem = ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0)
            for ep in selected:
                p_ids = encode_fn(ep.text)
                a_ids = encode_fn(ep.answer)
                if not p_ids or not a_ids:
                    continue
                st_nrem = self.init_state(1, chem=nrem_chem)
                for tid in p_ids:
                    _, st_nrem, _ = self.step_live(tid, st_nrem, chem=nrem_chem, use_ca3=True)
                st = self.init_state(1, chem=awake_chem)
                for tid in p_ids:
                    _, st, _ = self.step_live(tid, st, chem=awake_chem, use_ca3=False)
                target_seq = a_ids + ([self.cfg.eos_token_id] if a_ids[-1] != self.cfg.eos_token_id else [])
                for tid in target_seq:
                    if st.last_spikes:
                        replayed_keys.append(F.normalize(self._spike_raster_key(st.last_spikes), dim=0))
                    self.learn_online_token(
                        st, tid, lr=replay_lr, da_phasic=0.8,
                        mode="dg_fast", salience=ep.salience, tagged=True,
                    )
                    _, st, _ = self.step_live(tid, st, chem=awake_chem, use_ca3=False)
                ep.replay_count += 1
                report["swr_replayed"] += 1

        # SWS: гомеостаз медленных дельт и DG-синапсов
        slow_scale = 1.0 if sws_mode == "selective" else downscale
        kept = {}
        for tid, vec in self._online_token_deltas.items():
            scaled = vec * slow_scale
            if float(scaled.norm().item()) >= 1e-4:
                kept[tid] = scaled
        report["sws_pruned_tokens"] = len(self._online_token_deltas) - len(kept)
        report["sws_retained_motor_rows"] = len(kept)
        self._online_token_deltas = kept

        replay_mat = torch.stack(replayed_keys, dim=0) if (sws_mode == "selective" and replayed_keys) else None
        dg_kept = []
        dg_pruned = 0
        dg_protected = 0
        for entry in self._dg_synapses:
            if sws_mode == "uniform":
                scale = downscale
                p_thr = 1e-3
                is_prot = False
            else:
                replayed_match = id(entry) in replayed_ids
                if replay_mat is not None:
                    replayed_match = float((replay_mat @ entry["key"]).max().item()) >= 0.968
                is_prot = bool(entry.get("tagged", False)) and (
                    replayed_match or float(entry.get("salience", 0.0)) >= 0.7
                )
                if is_prot:
                    scale = 1.0
                    p_thr = 0.05
                    entry["replay_count"] = int(entry.get("replay_count", 0)) + int(replayed_match)
                    dg_protected += 1
                else:
                    scale = noise_downscale
                    p_thr = prune_threshold
            new_w = {tid: w * scale for tid, w in entry["weights"].items() if abs(w * scale) >= p_thr}
            if new_w:
                dg_kept.append({
                    **entry,
                    "key": entry["key"],
                    "weights": new_w,
                    "salience": float(entry.get("salience", 1.0)),
                    "tagged": bool(entry.get("tagged", False)),
                    "replay_count": int(entry.get("replay_count", 0)),
                })
            else:
                dg_pruned += 1
        self._dg_synapses = dg_kept
        report["sws_dg_synapses"] = len(dg_kept)
        report["sws_dg_pruned"] = dg_pruned
        report["sws_protected_synapses"] = dg_protected

        # REM: ассоциативное прощупывание пар эпизодов (прозрачно, без записи как истины)
        if len(eps) >= 2:
            pairs = 0
            for i in range(min(4, len(eps) - 1)):
                sim = float(torch.dot(eps[i].key, eps[i + 1].key))
                if math.isfinite(sim):
                    pairs += 1
            report["rem_pairs"] = pairs

        self._sleep_stats["cycles"] += 1
        self._sleep_stats["swr_replayed"] += report["swr_replayed"]
        self._sleep_stats["sws_transferred"] += report["sws_transferred_tokens"]
        return report

    @torch.no_grad()
    def generate_live(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        top_k: int = 40,
        chem: Optional[ChemModulation] = None,
        use_ca3: bool = False,
        allow_deliberation: bool = False,
        repetition_penalty: Optional[float] = None,
        stop_on_eos: bool = True,
        update_physiology: bool = False,
        adaptive_ne: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Свободная авторегрессивная генерация строго через Mode B (`step_live`)."""
        state = self.init_state(1, chem=chem)
        if repetition_penalty is None:
            repetition_penalty = 1.0 if self.cfg.spike_only else 1.12
        # A supplied initial state must not clamp ATP/Ado again at each tick.
        # При adaptive_ne NE ведёт контроллер, поэтому chem не должен перетирать state.chem.
        clamp_chem = None if (update_physiology or adaptive_ne) else chem
        seen = list(prompt_ids)
        logits = None
        total_delib = 0
        no_events = 0
        cortical_hits = 0
        ne_vals: List[float] = []
        for tid in prompt_ids:
            logits, state, info = self.step_live(
                tid, state, chem=clamp_chem, use_ca3=use_ca3, allow_deliberation=False,
                update_physiology=update_physiology, adaptive_ne=adaptive_ne,
            )
            total_delib += info["delib_ticks"]
            no_events += int(info["no_event"])
            cortical_hits += int(bool(info["cortical_gate"]))
            ne_vals.append(info["ne_used"])

        generated: List[int] = []
        finish_reason = "limit"
        for step_idx in range(max_new_tokens):
            assert logits is not None
            step_logits = logits[0].float().clone()
            if step_idx == 0 and self.cfg.eos_token_id is not None:
                step_logits[int(self.cfg.eos_token_id)] = -1e9
            if repetition_penalty != 1.0 and seen:
                for tok in set(seen[-64:]):
                    val = step_logits[tok]
                    step_logits[tok] = val / repetition_penalty if val > 0 else val * repetition_penalty
            if temperature <= 0.0:
                next_id = int(step_logits.argmax().item())
            else:
                scaled = step_logits / max(1e-4, temperature)
                if 0 < top_k < scaled.numel():
                    top_vals, top_idx = torch.topk(scaled, top_k)
                    probs = F.softmax(top_vals, dim=-1)
                    pick = int(torch.multinomial(probs, 1).item())
                    next_id = int(top_idx[pick].item())
                else:
                    probs = F.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, 1).item())
            if stop_on_eos and next_id == self.cfg.eos_token_id:
                finish_reason = "eos"
                break
            generated.append(next_id)
            seen.append(next_id)
            logits, state, info = self.step_live(
                next_id, state, chem=clamp_chem, use_ca3=use_ca3, allow_deliberation=allow_deliberation,
                update_physiology=update_physiology, adaptive_ne=adaptive_ne,
            )
            total_delib += info["delib_ticks"]
            no_events += int(info["no_event"])
            cortical_hits += int(bool(info["cortical_gate"]))
            ne_vals.append(info["ne_used"])

        return generated, {
            "finish_reason": finish_reason,
            "tokens_generated": len(generated),
            "unique_tokens": len(set(generated)),
            "total_delib_ticks": total_delib,
            "no_event_steps": no_events,
            "cortical_gate_steps": cortical_hits,
            "update_physiology": update_physiology,
            "adaptive_ne": adaptive_ne,
            "mean_ne": float(sum(ne_vals) / len(ne_vals)) if ne_vals else float(state.chem.ne),
            "final_ne": float(state.chem.ne),
            "final_ne_ema": float(state.ne_ema),
            "final_atp": state.chem.atp,
            "final_ado": state.chem.ado,
            "ca3_last": self.ca3.last_retrieval,
        }

    def export_checkpoint(self, tokenizer_sha256: str = "", metrics_history: Optional[List[Dict[str, Any]]] = None,
                          *, cortex_only: bool = False) -> Dict[str, Any]:
        """A cortex-only export contains learned A/B but no replay, CA3 or sparse motor rows."""
        if cortex_only:
            metrics_history = []
        return {
            "format": self.FORMAT,
            "config": self.cfg.to_dict(),
            "topology_manifest": self.topology_manifest(),
            "state_dict": {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()},
            "online_token_deltas": {} if cortex_only else {int(k): v.detach().to("cpu", copy=True) for k, v in self._online_token_deltas.items()},
            "online_token_rms": {} if cortex_only else dict(self._online_token_rms),
            "dg_synapses": [] if cortex_only else [
                {
                    "key": e["key"].detach().cpu(),
                    "cortical_trace": None if e.get("cortical_trace") is None else e["cortical_trace"].detach().cpu().clone(),
                    "replay_group": e.get("replay_group"),
                    "weights": {int(k): float(v) for k, v in e["weights"].items()},
                    "salience": float(e.get("salience", 1.0)),
                    "tagged": bool(e.get("tagged", False)),
                    "replay_count": int(e.get("replay_count", 0)),
                }
                for e in self._dg_synapses
            ],
            "dg_threshold": float(self._dg_threshold),
            "dg_sat": float(self._dg_sat),
            "ca3": (ApicalCA3Memory(
                self.cfg.d_model, max_episodes=self.cfg.ca3_max_episodes,
                min_resonance=self.cfg.ca3_min_resonance, key_dim=self.spike_key_dim,
            ).state_dict() if cortex_only else self.ca3.state_dict()),
            "sleep_stats": dict(self._sleep_stats),
            "tokenizer_sha256": tokenizer_sha256,
            "metrics_history": list(metrics_history or []),
        }

    @classmethod
    def from_checkpoint(cls, ckpt: Dict[str, Any], map_location: str | torch.device = "cpu") -> "SpikingConnectome":
        if ckpt.get("format") != cls.FORMAT:
            raise ValueError(f"Unsupported connectome format: {ckpt.get('format')!r}")
        cfg = ConnectomeConfig.from_dict({"spike_only": False, **ckpt["config"]})
        # Pattern-separation migration: legacy 0.968 merged distinct near-template
        # questions (key sim 0.96-0.99) into a single DG synapse; require
        # near-identical keys so new attributes get their own neuron.
        if cfg.dg_merge_threshold <= 0.968:
            cfg = replace(cfg, dg_merge_threshold=0.995)
        model = cls(cfg)
        state = ckpt["state_dict"]
        if (cfg.spike_only and state["plastic_a"].shape == (cfg.d_model, cfg.plastic_rank)
                and model.spike_key_dim != cfg.d_model):
            # Early spike-only pretraining wrote an unused D×R adapter. Only
            # a provably empty bank can migrate without losing learned content.
            if state["plastic_a"].any() or state["plastic_b"].any() or ckpt.get("dg_synapses"):
                raise ValueError("Incompatible pre-event cortical bank. Preserve it and migrate the base instead.")
            state = {**state, "plastic_a": torch.zeros_like(model.plastic_a)}
        model.load_state_dict(state, strict=True)
        model._online_token_deltas = {
            int(k): v.detach().cpu().float() for k, v in ckpt.get("online_token_deltas", {}).items()
        }
        model._online_token_rms = {int(k): float(v) for k, v in ckpt.get("online_token_rms", {}).items()}
        model._dg_synapses = [
            {
                "key": e["key"].detach().cpu().float(),
                "cortical_trace": None if e.get("cortical_trace") is None else e["cortical_trace"].detach().cpu().float().clone(),
                "replay_group": e.get("replay_group"),
                "weights": {int(k): float(v) for k, v in e["weights"].items()},
                "salience": float(e.get("salience", 1.0)),
                "tagged": bool(e.get("tagged", False)),
                "replay_count": int(e.get("replay_count", 0)),
            }
            for e in ckpt.get("dg_synapses", [])
        ]
        model._dg_threshold = float(ckpt.get("dg_threshold", model._dg_threshold))
        model._dg_sat = float(ckpt.get("dg_sat", model._dg_sat))
        if "ca3" in ckpt:
            model.ca3.load_state_dict(ckpt["ca3"])
            if model.ca3.key_dim != model.spike_key_dim and len(model.ca3) == 0:
                model.ca3.key_dim = model.spike_key_dim
        model._sleep_stats = dict(ckpt.get("sleep_stats", model._sleep_stats))
        return model.to(map_location)

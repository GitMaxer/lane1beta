"""Конфигурация Единого спайкового коннектома Ziwago и модуляторного состояния."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class ZoneSpec:
    """Спецификация одной функциональной корковой зоны."""

    name: str
    tau_m_ms: float
    tau_a_ms: float
    tau_syn_ms: float = 12.0
    has_apical_memory: bool = True
    has_role_binding: bool = False
    has_ca3_input: bool = False
    role_desc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ZoneSpec":
        return cls(**data)


def default_zones() -> Tuple[ZoneSpec, ...]:
    return (
        ZoneSpec(
            name="syntax_fast",
            tau_m_ms=10.0,
            tau_a_ms=30.0,
            tau_syn_ms=8.0,
            has_apical_memory=True,
            has_role_binding=False,
            has_ca3_input=False,
            role_desc="Быстрая морфология, субслова и локальные синтаксические переходы",
        ),
        ZoneSpec(
            name="syntax_mid",
            tau_m_ms=25.0,
            tau_a_ms=90.0,
            tau_syn_ms=14.0,
            has_apical_memory=True,
            has_role_binding=False,
            has_ca3_input=False,
            role_desc="Клаузы, согласование глагола и аргументов",
        ),
        ZoneSpec(
            name="role_binding",
            tau_m_ms=50.0,
            tau_a_ms=220.0,
            tau_syn_ms=20.0,
            has_apical_memory=True,
            has_role_binding=True,
            has_ca3_input=True,
            role_desc="NMDA-связывание содержания (базальный) и роли/CA3 (апикальный)",
        ),
        ZoneSpec(
            name="context_slow",
            tau_m_ms=120.0,
            tau_a_ms=500.0,
            tau_syn_ms=30.0,
            has_apical_memory=True,
            has_role_binding=True,
            has_ca3_input=True,
            role_desc="Медленный контекст, тема, намерение и эпизодический след",
        ),
    )


def large_zones() -> Tuple[ZoneSpec, ...]:
    return (
        ZoneSpec("syntax_fast_1", 8.0, 24.0, 6.0, True, False, False, "Быстрый лексический слой"),
        ZoneSpec("syntax_fast_2", 14.0, 45.0, 10.0, True, False, False, "Локальные синтаксические пары"),
        ZoneSpec("syntax_mid", 28.0, 100.0, 16.0, True, False, False, "Клаузы и аргументы"),
        ZoneSpec("role_binding_1", 50.0, 200.0, 22.0, True, True, True, "NMDA-связывание ролей I"),
        ZoneSpec("role_binding_2", 80.0, 320.0, 28.0, True, True, True, "NMDA-связывание ролей II"),
        ZoneSpec("context_slow", 150.0, 650.0, 40.0, True, True, True, "Длинный нарративный контекст"),
    )


@dataclass
class ConnectomeConfig:
    """Единая конфигурация коннектома для Mode A (GPU-созревание) и Mode B (живой организм)."""

    vocab_size: int = 50257
    eos_token_id: int = 50256
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1024
    max_seq_len: int = 256
    dt_ms: float = 10.0
    dendritic_kernel: int = 4
    burst_levels: int = 3  # discrete spikes in {-L..+L} per gamma bin (ON/OFF minicolumn)
    use_ternary_spikes: bool = True
    surrogate_mode: str = "fast_sigmoid"
    surrogate_k: float = 4.0
    mg_conc: float = 1.0
    tie_embeddings: bool = True
    dropout: float = 0.05
    ca3_max_episodes: int = 4096
    ca3_min_resonance: float = 0.35
    plastic_rank: int = 32
    metabolic_cost_per_spike: float = 0.008
    ado_gain_per_spike: float = 0.006
    atp_recovery_rate: float = 0.004
    ado_clearance_rate: float = 0.003
    ht_entropy_threshold: float = 2.6
    max_delib_ticks: int = 3
    zones: List[Dict[str, Any]] = field(
        default_factory=lambda: [z.to_dict() for z in default_zones()]
    )
    # Legacy checkpoints had a direct sensory residual. New brains never do.
    spike_only: bool = True
    # Адаптивный тонический LC-NE (Yerkes–Dodson): тонический NE следующего тика
    # задаётся сглаженной предиктивной энтропией (EMA), а не константой.
    adaptive_ne_min: float = 0.3
    adaptive_ne_max: float = 1.0
    adaptive_ne_entropy_lo: float = 2.2
    adaptive_ne_entropy_hi: float = 3.8
    adaptive_ne_ema: float = 0.9
    # Порог слияния DG-синапсов (паттерн-сепарация зубчатой извилины): ключ с
    # косинусом >= порога дописывается в существующий аттрактор, иначе создаётся новый.
    # 0.995: близкие шаблонные вопросы (sim 0.96-0.99) получают раздельные синапсы.
    dg_merge_threshold: float = 0.995

    def zone_specs(self) -> Tuple[ZoneSpec, ...]:
        return tuple(ZoneSpec.from_dict(z) for z in self.zones)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConnectomeConfig":
        return cls(**data)


@dataclass
class ChemModulation:
    """Единый пакет причинных нейромодуляторов и метаболики для Mode A и Mode B.

    Опорная точка (нейтральные множители = 1.0):
    ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0, da_phasic=0.0.
    """

    ach: float = 0.7
    ne: float = 0.3
    da_phasic: float = 0.0
    ht: float = 0.3
    atp: float = 1.0
    ado: float = 0.0
    zone_atp: Tuple[float, ...] | None = None
    zone_ado: Tuple[float, ...] | None = None

    def clamp(self) -> "ChemModulation":
        return ChemModulation(
            ach=max(0.0, min(2.0, float(self.ach))),
            ne=max(0.0, min(2.0, float(self.ne))),
            da_phasic=max(-2.0, min(2.0, float(self.da_phasic))),
            ht=max(0.0, min(2.0, float(self.ht))),
            atp=max(0.0, min(1.0, float(self.atp))),
            ado=max(0.0, min(1.0, float(self.ado))),
            zone_atp=(tuple(max(0.0, min(1.0, float(x))) for x in self.zone_atp)
                      if self.zone_atp is not None else None),
            zone_ado=(tuple(max(0.0, min(1.0, float(x))) for x in self.zone_ado)
                      if self.zone_ado is not None else None),
        )

    def atp_for(self, zone_idx: int) -> float:
        if self.zone_atp is not None and zone_idx < len(self.zone_atp):
            return max(0.0, min(1.0, float(self.zone_atp[zone_idx])))
        return max(0.0, min(1.0, float(self.atp)))

    def ado_for(self, zone_idx: int) -> float:
        if self.zone_ado is not None and zone_idx < len(self.zone_ado):
            return max(0.0, min(1.0, float(self.zone_ado[zone_idx])))
        return max(0.0, min(1.0, float(self.ado)))


def make_preset(name: str, **overrides: Any) -> ConnectomeConfig:
    presets = {
        "micro": dict(d_model=128, n_heads=4, d_ff=384, max_seq_len=128, burst_levels=3, plastic_rank=16),
        "small": dict(d_model=256, n_heads=4, d_ff=768, max_seq_len=256, burst_levels=3, plastic_rank=24),
        "base": dict(d_model=384, n_heads=6, d_ff=1024, max_seq_len=256, burst_levels=3, plastic_rank=32),
        "large": dict(
            d_model=512, n_heads=8, d_ff=1536, max_seq_len=512, burst_levels=3, plastic_rank=48,
            zones=[z.to_dict() for z in large_zones()],
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}; choose from {sorted(presets)}")
    params = dict(presets[name])
    params.update(overrides)
    return ConnectomeConfig(**params)

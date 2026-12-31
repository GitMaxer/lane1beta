"""SDR-кодирование: LCA sparse coding (§II.1.1, Rozell 2008).

Плотный вектор → разреженный распределённый код (2048 нейронов, 2-5%
активных в каноне). LCA минимизирует E = ½‖x-Φa‖² + λΣ|a_i| через
локальную динамику конкурирующих нейронов:

  τ_du_i/dt = -u_i + b_i - Σ_{j≠i} G_ij a_j   (b=Φᵀx, G=ΦᵀΦ-I)
  a_i = T_λ(u_i) — мягкий порог

Обучение словаря Hebbian: ΔΦ = η_dict(x-Φa)aᵀ + нормировка колонок.
"""
from __future__ import annotations

import math
from numbers import Integral
from typing import Dict, List, Optional

import torch

from ..config import EncoderCfg


_INTEGER_TENSOR_DTYPES = tuple(
    getattr(torch, name) for name in
    ("uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64")
    if hasattr(torch, name)
)


def _exact_nonnegative_id(value, label="token ID"):
    """Read an integer address, not a coerced float, mask or sequence."""
    if type(value) is int:
        result = value
    elif isinstance(value, Integral) and not isinstance(value, bool):
        result = int(value)
    elif (torch.is_tensor(value) and value.ndim == 0
          and value.layout == torch.strided and value.dtype in _INTEGER_TENSOR_DTYPES):
        result = int(value.item())
    else:
        raise ValueError(f"{label} must be a nonnegative integer scalar")
    if result < 0:
        raise ValueError(f"{label} must be nonnegative")
    return result


class LCASparseEncoder:
    """Locally Competitive Algorithm — разреженный энкодер.

    СТАТУС В ЖИВОМ ПУТИ: единственное место создания — `cortex/hierarchy.py:236`
    (`CorticalHierarchy`), а сам `CorticalHierarchy` нигде не создаётся (коры
    иерархии нет — плоская MoE-кора `cortex/moe_cortex.py`). Модуль рабочий,
    но без владельца: врезка — либо миграция `CorticalHierarchy` в живой контур,
    либо удаление вместе с ним.
    """

    def __init__(self, input_dim: int, cfg: EncoderCfg, seed: int = 0):
        self.cfg = cfg
        self.n, self.d = cfg.n_sdr, input_dim
        g = torch.Generator().manual_seed(seed)
        self.phi = torch.randn(self.d, self.n, generator=g) / (self.d ** 0.5)
        # Legacy state slots are retained for snapshot/API compatibility. The
        # current batch encoder is stateless and uses local u/a tensors.
        self.u = torch.zeros(self.n)
        self.a = torch.zeros(self.n)

    def reset_state(self) -> None:
        self.u.zero_()
        self.a.zero_()

    def to(self, device: torch.device | str) -> "LCASparseEncoder":
        """Move the dictionary and retained compatibility slots to a device."""
        self.phi = self.phi.to(device=device)
        self.u = self.u.to(device=device)
        self.a = self.a.to(device=device)
        return self

    def encode(self, x: torch.Tensor, steps: Optional[int] = None,
               learn: bool = True) -> torch.Tensor:
        """x [B,D] → SDR [B,N] (0/1).

        Биологическая эффективность: вместо явной матрицы Грамма G=ΦᵀΦ-I
        размера [N,N] и произведения a @ G за O(B·N²), латеральное торможение
        считается через реконструкцию (a @ Φᵀ) @ Φ - a за O(B·N·D),
        а при неизменном входе используется ускоренный шаг релаксации.
        """
        c = self.cfg
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(f"x must have shape [batch, {self.d}], got {tuple(x.shape)}")
        if x.device != self.phi.device:
            raise ValueError(
                f"x is on {x.device}, but the LCA dictionary is on {self.phi.device}; "
                "call encoder.to(x.device) first"
            )
        if not torch.is_floating_point(x) or x.dtype != self.phi.dtype:
            raise ValueError(f"x must use dictionary floating dtype {self.phi.dtype}")
        tau_lca = float(c.tau_lca)
        if not math.isfinite(tau_lca) or tau_lca <= 0.0:
            raise ValueError(f"tau_lca must be finite and positive, got {tau_lca!r}")
        # Explicit Euler needs a maximum step for stability, not a minimum.
        dt_tau = min(0.25, 1.0 / tau_lca)
        n_steps = min(steps if steps is not None else c.lca_steps, 6)
        b = x @ self.phi                                  # [B,N]
        u = b.clone()
        for _ in range(n_steps):
            a = torch.relu(u - c.sparsity_lambda)         # soft threshold
            # G = ΦᵀΦ - I  =>  a @ G = (a @ Φᵀ) @ Φ - a
            lat_inh = (a @ self.phi.t()) @ self.phi - a
            u = u + dt_tau * (-u + b - lat_inh)
        a = torch.relu(u - c.sparsity_lambda)
        # k-WTA до целевой доли — стабилизирует разреженность
        k = max(1, int(c.active_frac * self.n))
        thr = a.topk(k, dim=1).values[:, -1:]
        sdr = (a >= thr).float() * (a > 0).float()
        if learn:
            recon_err = x - a @ self.phi.t()
            dphi = recon_err.t() @ a / max(1, x.shape[0])
            self.phi += c.dict_lr * dphi
            self.phi /= self.phi.norm(dim=0, keepdim=True).clamp(min=1e-6)
        return sdr


class HashedCorticalSDREncoder:
    """D2 (archnext.txt): Биологически правдоподобный разреженный энкодер O(log V)
    для словаря 50 000+ слов при < 1M параметров и < 1000 операций на токен.

    Принцип работы (Multi-Module Grid Hashing + Fly Mushroom Body Projection,
    Dasgupta et al., Science 2017; Fiete et al., 2008):
      - Поле SDR из N_sdr = 2048 нейронов разделено на M = 8 гиперколонок по B = 256 миниколонок.
      - Вместо хранения плотной матрицы V × N_sdr (50 000 × 2048 = 102.4M весов),
        используется компактный банк синаптических ядер гиперколонок размера
        [M, B, D_micro] = [8, 256, 32] = 65 536 параметров (0.065M < 1M!).
      - Каждый токен v ∈ [0, V) через M = 8 универсальных взаимно-простых модульных
        хэш-траекторий h_m(v) адресует локальное окно из W = 16 миниколонок внутри
        каждой гиперколонки m и выполняет локальный k-WTA (w = 5 победителей из 16).
      - Число операций на 1 токен: M × W × 4 ≈ 8 × 16 × 4 = 512 операций (< 1000 ops/token!),
        а пространство идеальных кодов имеет размер C(256, 5)^8 > 10^70. Это верхняя оценка
        ёмкости; универсальное хэширование само по себе не гарантирует нулевые коллизии.
    """

    def __init__(
        self,
        vocab_size: int = 50_000,
        n_sdr: int = 2048,
        n_modules: int = 8,
        active_per_module: int = 5,
        d_micro: int = 32,
        window_size: int = 16,
        seed: int = 42,
    ):
        assert n_sdr % n_modules == 0, "n_sdr must be divisible by n_modules"
        self.vocab_size = int(vocab_size)
        self.n_sdr = int(n_sdr)
        self.n_modules = int(n_modules)
        self.bins_per_module = self.n_sdr // self.n_modules  # 256
        self.active_per_module = int(active_per_module)      # 5 (итого 40 активных из 2048 ≈ 2%)
        self.d_micro = int(d_micro)
        self.window_size = min(int(window_size), self.bins_per_module)

        g = torch.Generator().manual_seed(seed)
        # Компактный банк весов: 8 * 256 * 32 = 65,536 параметров (< 1M!)
        self.micro_weights = (
            torch.randn(self.n_modules, self.bins_per_module, self.d_micro, generator=g)
            / (self.d_micro ** 0.5)
        )
        self.learn_updates = 0
        # Взаимно-простые множители для универсального двойного хэширования Картера-Вегмана
        primes1 = [2654435761, 2246822519, 3266489917, 668265263, 374761393, 1274126177, 198491317, 92821]
        primes2 = [1640531527, 2971215073, 1140071481, 3141592653, 2718281829, 1414213563, 1732050807, 2236067977]
        self.hash_primes = torch.tensor(primes1[: self.n_modules], dtype=torch.long)
        self.hash_primes2 = torch.tensor(primes2[: self.n_modules], dtype=torch.long)
        self.hash_offsets = torch.arange(self.n_modules, dtype=torch.long) * 7919 + 101
        self.window_arange = torch.arange(self.window_size, dtype=torch.long)
        self.module_base = (torch.arange(self.n_modules, dtype=torch.long) * self.bins_per_module).unsqueeze(0)

    def num_parameters(self) -> int:
        """Общее число обучаемых параметров энкодера (< 1 000 000)."""
        return int(self.micro_weights.numel())

    def to(self, device: torch.device | str) -> "HashedCorticalSDREncoder":
        """Move learned weights and hash-index buffers together."""
        for name in (
            "micro_weights", "hash_primes", "hash_primes2", "hash_offsets",
            "window_arange", "module_base",
        ):
            setattr(self, name, getattr(self, name).to(device=device))
        return self

    def ops_per_token(self) -> int:
        """Верхняя оценка элементарных операций на кодирование одного токена (< 1 000)."""
        # M хэшей + M * W скалярных оценок/сравнений локального окна + top-k
        return int(self.n_modules * (4 + self.window_size * 4))

    def encode_tokens(self, token_ids: torch.Tensor, learn: bool = False, lr: float = 0.01) -> torch.Tensor:
        """Быстрое O(M * W) разреженное кодирование батча ID токенов [B] → SDR [B, N_sdr]."""
        if (not torch.is_tensor(token_ids) or token_ids.layout != torch.strided
                or token_ids.dtype not in _INTEGER_TENSOR_DTYPES or token_ids.ndim not in (0, 1)):
            raise ValueError("token IDs must be a scalar or one-dimensional integer tensor")
        # Widen integer metadata before hashing. A uint64 that cannot fit the
        # historical signed-long hash representation wraps negative, and is
        # rejected instead of becoming another lexical address.
        token_ids = token_ids.long()
        if bool((token_ids < 0).any()):
            raise ValueError("token IDs must be nonnegative signed-long addresses")
        if learn and not math.isfinite(float(lr)):
            raise ValueError("SDR learning lr must be finite")
        if token_ids.dim() == 0:
            token_ids = token_ids.unsqueeze(0)
        if token_ids.device != self.micro_weights.device:
            # Token IDs are metadata inputs, not learned state. Keep them on
            # the encoder's owner device so callers such as the BPE VSA binder
            # can pass their natural CPU IDs after Flat.to(cuda). The encoded
            # SDR remains on the encoder device and is consumed there.
            token_ids = token_ids.to(device=self.micro_weights.device)
        t_long = token_ids.view(-1, 1) + 1  # [B, 1], смещение от 0
        bsz = t_long.shape[0]

        # 1. Двойное универсальное хэширование с битовым перемешиванием (xorshift mix):
        #    гарантирует независимые траектории (h1 + w * h2_odd) mod 256 в каждой из M=8 гиперколонок
        h1_raw = t_long * self.hash_primes.unsqueeze(0) + self.hash_offsets.unsqueeze(0)
        h1 = (h1_raw ^ (h1_raw >> 13) ^ (h1_raw >> 7)).abs()
        h2_raw = t_long * self.hash_primes2.unsqueeze(0) + (self.hash_offsets.unsqueeze(0) * 31)
        h2 = ((h2_raw ^ (h2_raw >> 11) ^ (h2_raw >> 5)).abs() * 2 + 1)  # всегда нечётный шаг (взаимно прост с 256)

        start_bins = h1 % self.bins_per_module  # [B, M]
        step_bins = h2 % self.bins_per_module   # [B, M]

        # 2. Непересекающееся псевдослучайное подмножество W = 16 миниколонок: [B, M, W]
        w_idx = self.window_arange.view(1, 1, -1)
        win_bins = (start_bins.unsqueeze(-1) + w_idx * step_bins.unsqueeze(-1)) % self.bins_per_module

        # 3. Детерминированная фазовая модуляция внутри подмножества W (без O(V) таблицы):
        phase_key = (((h1 >> 8) ^ (h2 >> 4)) % self.d_micro).unsqueeze(-1)  # [B, M, 1]
        mod_idx = torch.arange(
            self.n_modules, dtype=torch.long, device=self.micro_weights.device
        ).view(1, self.n_modules, 1)
        local_scores = self.micro_weights[mod_idx, win_bins, (phase_key + w_idx * 5) % self.d_micro]

        # 4. Локальный k-WTA внутри каждого окна размера W = 16: [B, M, k]
        top_vals, top_local_idx = local_scores.topk(self.active_per_module, dim=-1)
        winner_bins = torch.gather(win_bins, dim=-1, index=top_local_idx)  # [B, M, k]
        global_indices = (winner_bins + self.module_base.unsqueeze(-1)).reshape(bsz, -1)  # [B, M*k]

        sdr = torch.zeros(bsz, self.n_sdr, dtype=torch.float32, device=token_ids.device)
        sdr.scatter_(1, global_indices.to(token_ids.device), 1.0)

        if learn:
            winner_channels = (phase_key + top_local_idx * 5) % self.d_micro
            # Локальное Хеббовское укрепление выигравших синаптических ядер
            with torch.no_grad():
                # Обновляем ровно те фазовые каналы, которые участвовали в local_scores.
                # accumulate=True сохраняет сумму, если разные токены выбрали один индекс.
                self.micro_weights.index_put_(
                    (mod_idx.expand_as(winner_bins), winner_bins, winner_channels),
                    lr * (1.0 - top_vals),
                    accumulate=True,
                )
            self.learn_updates += 1
        return sdr

    def export_state_dict(self) -> Dict[str, object]:
        """Экспорт обучаемого банка и счётчика локальных обновлений."""
        return {
            "micro_weights": self.micro_weights.detach().clone(),
            "learn_updates": int(self.learn_updates),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Восстановить только состояние этого энкодера с проверкой формы."""
        weights = state.get("micro_weights")
        if (not isinstance(weights, torch.Tensor) or tuple(weights.shape) != tuple(self.micro_weights.shape)
                or weights.layout != torch.strided or weights.is_complex() or weights.is_quantized):
            raise ValueError("micro_weights must be a real tensor with the encoder's declared shape.")
        if not bool(torch.isfinite(weights).all()):
            raise ValueError("micro_weights must be finite.")
        updates = _exact_nonnegative_id(state.get("learn_updates", 0), "learn_updates")
        candidate = weights.to(self.micro_weights).detach().clone()
        if not bool(torch.isfinite(candidate).all()):
            raise ValueError("micro_weights must be finite after materialization.")
        self.micro_weights = candidate
        self.learn_updates = updates


class MorphoSemanticCorticalEncoder:
    """Ziwago-Prime v9.0 (32-Core Intelligence Edition):
    Морфо-Семантический Хэш-Кортикальный SDR Энкодер (`MorphoSemanticCorticalEncoder`, `N_sdr = 2048`, `M = 8` модулей).

    Разделяет 8 гиперколонок по `B = 256` миниколонок (`8 × 256 = 2048` нейронов, `40` активных = `1.95%` разреженность)
    на комплементарные когнитивно-лингвистические каналы:
      - Модули 0–1 (Брока BA44 / Синтаксическая роль и аниматность): слова одной части речи и ролевого класса
        разделяют устойчивое синтаксическое подпространство;
      - Модули 2–4 (Корень и Морфемная n-грамма + Суффикс времени/числа `-ed`, `-ing`, `-s`, `-ly`, `un-`):
        однокоренные слова (`walk`, `walked`, `walking`) и морфологически близкие понятия имеют контролируемое
        перекрытие SDR-кодов, обеспечивая мгновенное обобщение на OOV-слова;
      - Модули 5–7 (Индивидуальный лексический хэш Картера–Вегмана via `HashedCorticalSDREncoder`):
        лексическое разделение с высокой размерностью кода; абсолютная уникальность хэш-кодов не гарантируется.
    """

    def __init__(
        self,
        vocab_size: int = 50_000,
        n_sdr: int = 2048,
        n_modules: int = 8,
        active_per_module: int = 5,
        d_out: int = 64,
        seed: int = 42,
    ):
        self.base_hashed = HashedCorticalSDREncoder(
            vocab_size=vocab_size,
            n_sdr=n_sdr,
            n_modules=n_modules,
            active_per_module=active_per_module,
            seed=seed,
        )
        self.n_sdr = int(n_sdr)
        self.n_modules = int(n_modules)
        self.bins_per_module = self.n_sdr // self.n_modules
        self.active_per_module = int(active_per_module)
        self.d_out = int(d_out)

        g = torch.Generator().manual_seed(seed + 13)
        # Fixed seeded random projection (reservoir-style), not an orthogonal or
        # trained matrix. `learn=True` updates the hashed SDR encoder only.
        self.w_proj = torch.randn(self.d_out, self.n_sdr, generator=g) / (self.active_per_module * self.n_modules) ** 0.5
        self._word_sdr_cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def to(self, device: torch.device | str) -> "MorphoSemanticCorticalEncoder":
        """Move the lexical encoder, projection, and cached SDRs together."""
        self.base_hashed.to(device)
        self.w_proj = self.w_proj.to(device=device)
        self._word_sdr_cache = {
            key: value.to(device=device) for key, value in self._word_sdr_cache.items()
        }
        return self

    @staticmethod
    def _extract_stem_and_affix(word: str) -> tuple[str, str]:
        w = word.lower().strip()
        if len(w) <= 3:
            return w, "none"
        for suf in ("ing", "ed", "ly", "er", "est", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                stem = w[: -len(suf)]
                if stem.endswith("i") and suf in ("ed", "es"):
                    stem = stem[:-1] + "y"
                return stem, f"suf_{suf}"
        for pref in ("un", "re", "in", "dis"):
            if w.startswith(pref) and len(w) - len(pref) >= 3:
                return w[len(pref) :], f"pref_{pref}"
        return w, "none"

    @staticmethod
    def _stable_str_hash(text: str, salt: int = 0) -> int:
        h = (2166136261 ^ salt) & 0xFFFFFFFF
        for ch in text:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        return int(h)

    def encode_word(
        self,
        word: str,
        token_id: int = 1,
        role_id: int = 2,
        learn: bool = False,
    ) -> torch.Tensor:
        """Кодирует слово (включая OOV) в разреженный 2048-мерный SDR с 40 активными нейронами."""
        key = (word, int(token_id), int(role_id))
        if not learn and key in self._word_sdr_cache:
            return self._word_sdr_cache[key].clone()

        token = torch.tensor([token_id], device=self.base_hashed.micro_weights.device)
        base_sdr = self.base_hashed.encode_tokens(token, learn=learn)[0].clone()
        # Перезаписываем первые 5 гиперколонок морфо-синтаксическими и корневыми кодами,
        # сохраняя модули 5..7 от индивидуального лексического хэша Картера–Вегмана
        base_sdr[: 5 * self.bins_per_module].zero_()

        stem, affix = self._extract_stem_and_affix(word)
        tri_root = stem[:3] if len(stem) >= 3 else stem

        # Модули 0..1: синтаксическая роль (role_id) + морфологический класс
        for m in (0, 1):
            base_off = m * self.bins_per_module
            h_role = self._stable_str_hash(f"role_{role_id}_{affix}", salt=m * 97 + 11)
            for k in range(self.active_per_module):
                bin_i = (h_role + k * 37 + role_id * 19) % self.bins_per_module
                base_sdr[base_off + bin_i] = 1.0

        # Модули 2..3: корневая морфема (stem + 3-char root) -> общие биты у walk / walked / walking
        for m in (2, 3):
            base_off = m * self.bins_per_module
            h_stem = self._stable_str_hash(stem if m == 2 else tri_root, salt=m * 131 + 29)
            for k in range(self.active_per_module):
                bin_i = (h_stem + k * 43) % self.bins_per_module
                base_sdr[base_off + bin_i] = 1.0

        # Модуль 4: аффиксная и фонотактическая сигнатура (начало + конец слова)
        base_off = 4 * self.bins_per_module
        phon_sig = f"{word[:2]}_{word[-2:]}_{affix}"
        h_phon = self._stable_str_hash(phon_sig, salt=509)
        for k in range(self.active_per_module):
            bin_i = (h_phon + k * 53) % self.bins_per_module
            base_sdr[base_off + bin_i] = 1.0

        if not learn and len(self._word_sdr_cache) < 8192:
            # The cache owns its tensor; callers may safely mask or edit their copy.
            self._word_sdr_cache[key] = base_sdr.detach().clone()
        return base_sdr

    def project_to_cortex(
        self,
        word: str,
        token_id: int = 1,
        role_id: int = 2,
        learn: bool = False,
    ) -> torch.Tensor:
        """Project the SDR to [d_out]; learn=True updates the hashed encoder, not w_proj."""
        sdr = self.encode_word(word, token_id=token_id, role_id=role_id, learn=learn)
        idx = torch.nonzero(sdr > 0.0, as_tuple=False).flatten()
        if idx.numel() == 0:
            return torch.zeros(self.d_out, device=self.w_proj.device)
        return self.w_proj[:, idx].sum(dim=-1)

    def sdr_overlap(self, word_a: str, role_a: int, word_b: str, role_b: int, id_a: int = 10, id_b: int = 11) -> float:
        """Вычисляет долю совпадающих активных битов между двумя словами (для проверки морфо-обобщения)."""
        sdr_a = self.encode_word(word_a, token_id=id_a, role_id=role_a, learn=False)
        sdr_b = self.encode_word(word_b, token_id=id_b, role_id=role_b, learn=False)
        inter = float((sdr_a * sdr_b).sum().item())
        denom = max(1.0, float(sdr_a.sum().item()))
        return round(inter / denom, 4)


class CompositionalVSABPEEncoder:
    """Задача next11.txt: Композиционный VSA-Энкодер для словаря GPT-2 (50 257 токенов) без плотной матрицы `[50257, 2048]`.

    Принцип работы:
      1. Базовый словарь (`n_base = 2048` самых частых BPE-токенов: байты `0..255`, артикли, предлоги, базовые корни `256..2047`):
         - Хранит компактные статические SDR-паттерны только для `2048` базовых BPE-токенов:
           `base_active_bins` формы `[2048, 8, 5]` (`uint8`, всего `80 КБ` вместо `411 МБ` плотной матрицы `[50257, 2048]`!).
      2. Композиционные токены (`2048..50256`, 48 209 токенов):
         - НЕ хранит для них статических векторов.
         - Использует BPE-дерево из `data/gpt2/merges.txt`, чтобы разбить любой токен на его морфемные/корневые
           компоненты из базового пула `0..2047`, и ВЫЧИСЛЯЕТ его SDR-паттерн (2048 нейронов, 40 активных = 8 модулей × 5)
           на лету через VSA-связывание (Sparse Block-Code модульный циклический сдвиг + композиционный VSA-ключ
           для `HashedCorticalSDREncoder`).
      3. Разрешение OOV-слов (например, `"cryptodragon"` -> `"crypto"` + `"dragon"`):
         - Находит самые длинные известные морфемы в словаре GPT-2 (`"crypto"`, `"dragon"`),
           связывает их SDR-паттерны через VSA-оператор (сохраняя 50% активных пучков от первой морфемы и
           50% циклически сдвинутых пучков от второй морфемы), так что `"cryptodragon"` одновременно
           резонирует в коре и с `"crypto"`, и с `"dragon"`!
    """

    def __init__(
        self,
        vocab_path: str,
        merges_path: str,
        n_base: int = 2048,
        n_sdr: int = 2048,
        n_modules: int = 8,
        active_per_module: int = 5,
        d_out: int = 64,
        seed: int = 42,
    ):
        import json
        from pathlib import Path

        self.n_base = int(n_base)
        self.n_sdr = int(n_sdr)
        self.n_modules = int(n_modules)
        if (not 1 <= self.n_modules <= 8 or self.n_sdr <= 0
                or self.n_sdr % self.n_modules):
            raise ValueError("VSA geometry requires 1–8 modules and divisible positive SDR width")
        self.bins_per_module = self.n_sdr // self.n_modules  # 256
        self.active_per_module = int(active_per_module)      # 5 (итого 40 активных нейронов из 2048)
        self.d_out = int(d_out)
        # Base addresses are persisted as uint8: a wider module silently
        # truncates high bins and changes their anatomical identity. The
        # hashed winner window is at most 16 candidate positions.
        if not 1 <= self.bins_per_module <= 256:
            raise ValueError("VSA base bin addresses require 1–256 bins per module")
        if not 1 <= self.active_per_module <= min(16, self.bins_per_module):
            raise ValueError("VSA active bins exceed the hashed winner window")

        v_file = Path(vocab_path)
        m_file = Path(merges_path)
        with v_file.open("r", encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)
        if not isinstance(self.vocab, dict) or not self.vocab:
            raise ValueError("BPE vocabulary must be a nonempty token-to-ID mapping")
        self.id_to_token: dict[int, str] = {
            _exact_nonnegative_id(v, "BPE vocabulary token ID"): k for k, v in self.vocab.items()
        }
        if len(self.id_to_token) != len(self.vocab):
            raise ValueError("BPE vocabulary token IDs must be unique")
        self.vocab_size = len(self.vocab)  # 50,257

        # Строим BPE-дерево слияний из merges.txt: token_id -> (left_id, right_id)
        self.bpe_children: dict[int, tuple[int, int]] = {}
        # Retained as checkpoint/API metadata; inference only needs bpe_children.
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        if m_file.exists():
            lines = m_file.read_text(encoding="utf-8").splitlines()
            merge_lines = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#version:")]
            for rank, ln in enumerate(merge_lines):
                parts = ln.split(" ")
                if len(parts) == 2:
                    a_str, b_str = parts[0], parts[1]
                    self.bpe_ranks[(a_str, b_str)] = rank
                    merged_str = a_str + b_str
                    if merged_str in self.vocab and a_str in self.vocab and b_str in self.vocab:
                        m_id = self.vocab[merged_str]
                        if m_id >= self.n_base:
                            self.bpe_children[m_id] = (self.vocab[a_str], self.vocab[b_str])

        # Внутренний кортикальный SDR-энкодер (2048 нейронов, 40 активных)
        self.hashed_sdr = HashedCorticalSDREncoder(
            vocab_size=self.vocab_size,
            n_sdr=self.n_sdr,
            n_modules=self.n_modules,
            active_per_module=self.active_per_module,
            seed=seed,
        )

        # Статические SDR-паттерны ТОЛЬКО для 2048 базовых BPE-токенов (0..2047):
        # Храним индексы активных миниколонок [2048, 8, 5] в uint8 (всего 81,920 байт!)
        base_ids = torch.arange(self.n_base, dtype=torch.long)
        base_sdrs = self.hashed_sdr.encode_tokens(base_ids, learn=False)  # [2048, 2048]
        base_bins = torch.zeros(self.n_base, self.n_modules, self.active_per_module, dtype=torch.uint8)
        for m in range(self.n_modules):
            m_slice = base_sdrs[:, m * self.bins_per_module : (m + 1) * self.bins_per_module]
            top_idx = m_slice.topk(self.active_per_module, dim=-1).indices.to(torch.uint8)
            base_bins[:, m, :] = top_idx
        self.base_active_bins = base_bins  # [2048, 8, 5] uint8 — единственная статическая таблица токенов!

        g = torch.Generator().manual_seed(seed + 19)
        # Fixed seeded random projection; this class has no projection-learning
        # objective, so the matrix remains unchanged during token encoding.
        self.w_proj = (
            torch.randn(self.d_out, self.n_sdr, generator=g)
            / (self.active_per_module * self.n_modules) ** 0.5
        )
        self.module_offsets = (torch.arange(self.n_modules, dtype=torch.long) * self.bins_per_module).view(self.n_modules, 1)

    def decompose_to_base_tokens(self, token_id: int) -> List[int]:
        """Раскладывает токен по BPE-дереву, сохраняя ID неразрешённых листьев.

        Лист выше ``n_base``, для которого нет записи merge, остаётся явным
        ID. Вызывающий код может выбрать отдельный fallback, но не должен
        молча отождествлять его с базовым токеном через modulo.
        """
        tid = _exact_nonnegative_id(token_id)
        if tid < self.n_base:
            return [tid]
        stack = [tid]
        leaves: List[int] = []
        while stack:
            cur = stack.pop()
            if cur < self.n_base or cur not in self.bpe_children:
                leaves.append(cur)
            else:
                left_id, right_id = self._checked_bpe_children(cur)
                if left_id >= cur or right_id >= cur:
                    # Standard BPE merges descend in token ID, proving this
                    # fast path cannot cycle. Custom vocabularies need not be
                    # topologically numbered; use the full path-aware walk.
                    return self._decompose_general_tree(tid)
                stack.append(right_id)
                stack.append(left_id)
        return leaves

    def _checked_bpe_children(self, parent: int) -> tuple[int, int]:
        children = self.bpe_children[parent]
        if not isinstance(children, (list, tuple)) or len(children) != 2:
            raise ValueError("BPE merge must contain exactly two token IDs")
        left, right = children
        if type(left) is int and type(right) is int and left >= 0 and right >= 0:
            return left, right
        return (_exact_nonnegative_id(left, "BPE child token ID"),
                _exact_nonnegative_id(right, "BPE child token ID"))

    def _decompose_general_tree(self, tid: int) -> List[int]:
        """Iterative DFS, rejecting cycles without deduplicating repeated leaves."""
        stack = [(tid, False)]
        active = set()
        leaves = []
        while stack:
            cur, exiting = stack.pop()
            if exiting:
                active.remove(cur)
            elif cur < self.n_base or cur not in self.bpe_children:
                leaves.append(cur)
            else:
                if cur in active:
                    raise ValueError(f"Cyclic BPE decomposition at token {cur}")
                active.add(cur)
                left_id, right_id = self._checked_bpe_children(cur)
                stack.extend(((cur, True), (right_id, False), (left_id, False)))
        return leaves

    def _fallback_tag_bins(self) -> tuple[int, ...]:
        """Find a module-0 pattern absent from every stored base token.

        VSA composites preserve the first base leaf's module-0 pattern. This
        reserved tag therefore distinguishes unresolved token IDs from both
        base tokens and complete BPE compositions.
        """
        import itertools

        if (self.n_modules < 2 or self.active_per_module < 1
                or self.active_per_module > self.bins_per_module):
            raise ValueError("unresolved-token encoding requires at least two modules and one active bin")
        occupied = {
            tuple(sorted(int(v) for v in row))
            for row in self.base_active_bins[:, 0, :].tolist()
        }
        for candidate in itertools.combinations(range(self.bins_per_module), self.active_per_module):
            if candidate not in occupied:
                return candidate
        raise RuntimeError("could not reserve a module-0 tag for unresolved BPE tokens")

    def _unresolved_token_bins(self, token_id: int, *, fallback_tag=None) -> torch.Tensor:
        """Encode the legacy unresolved BPE ID bin pattern.

        The module-0 tag reserves a separate namespace. The *ordered* remaining
        rows include base-``bins_per_module`` digits, but the SDR discards row
        order and may alias distinct IDs (see Wave31 collision audit). The
        nominal digit capacity is therefore not a collision-free SDR capacity.
        Preserve the existing codebook; a new encoding needs explicit migration.
        """
        tid = _exact_nonnegative_id(token_id)
        capacity = self.bins_per_module ** (self.n_modules - 1)
        if tid >= capacity:
            raise ValueError(
                f"unresolved token ID {tid} exceeds the nominal fallback digit capacity {capacity}")

        device = self.base_active_bins.device
        result = torch.empty(self.n_modules, self.active_per_module,
                             dtype=torch.long, device=device)
        tag = list(self._fallback_tag_bins() if fallback_tag is None else fallback_tag)
        result[0] = torch.tensor(tag, dtype=torch.long, device=device)
        remaining_id = tid
        for module in range(1, self.n_modules):
            digit = remaining_id % self.bins_per_module
            remaining_id //= self.bins_per_module
            chosen = [digit]
            candidate = (tid * 1103515245 + (module + 1) * 12345 + 0x9E3779B9) % self.bins_per_module
            while len(chosen) < self.active_per_module:
                if candidate not in chosen:
                    chosen.append(candidate)
                candidate = (candidate + 1) % self.bins_per_module
            result[module] = torch.tensor(chosen, dtype=torch.long, device=device)
        return result

    def _vsa_bind_bins(self, bins_list: List[torch.Tensor]) -> torch.Tensor:
        """Выполняет композиционное VSA-связывание (`Sparse Block-Codes` + циклический сдвиг)
        последовательности базовых морфемных кодов `[8, 5]` на лету:
          - Модули 0..2 удерживают головной и хвостовой базовые корни с позиционным циклическим сдвигом;
          - Модули 3..4 выполняют поблочное модульное связывание `(bin_a + bin_b + pos_shift) mod 256`;
          - Модули 5..7 подают связанный VSA-ключ в `HashedCorticalSDREncoder` (2048 нейронов, 40 активных)."""
        if len(bins_list) == 1:
            return bins_list[0].long()

        first_b = bins_list[0].long()
        last_b = bins_list[-1].long()
        device = first_b.device
        out_bins = torch.zeros(self.n_modules, self.active_per_module,
                               dtype=torch.long, device=device)

        # Модули 0..1: первый корень морфемы (префикс/основа)
        out_bins[0] = first_b[0]
        out_bins[1] = first_b[1]
        # Модуль 2: последний корень морфемы (суффикс/второй корень) с циклическим сдвигом +17
        out_bins[2] = (last_b[2] + 17) % self.bins_per_module

        # Модули 3..4: VSA модульное связывание всех компонентов дерева BPE по круговому сдвигу
        # Canonical base leaves are tiny CPU uint8 bin tables (8x5). Reading
        # each table once avoids a sequence of tiny tensor roll/mod/reduce
        # launches per leaf. Python integers reproduce the same ordered
        # modular recurrence and hash exactly: all uint8 inputs, bounded
        # leaf length and 256-bin geometry fit the historical int64 operations.
        packed = None
        if (2 <= len(bins_list) <= 512 and self.n_modules == 8
                and self.active_per_module == 5 and self.bins_per_module == 256
                and all(type(b) is torch.Tensor and b.device.type == "cpu"
                        and b.dtype == torch.uint8 and b.layout == torch.strided
                        and b.shape == (8, 5) and b.is_contiguous()
                        and not b.is_neg() for b in bins_list)):
            packed = [b.tolist() for b in bins_list]
            acc3, acc4 = packed[0][3][:], packed[0][4][:]
            for pos, b in enumerate(packed[1:], start=1):
                acc3 = [(v + b[3][(j-pos) % 5] + pos*13) % 256 for j, v in enumerate(acc3)]
                acc4 = [(v + b[4][(j-2*pos) % 5] + pos*29) % 256 for j, v in enumerate(acc4)]
        else:
            acc3 = first_b[3].clone()
            acc4 = first_b[4].clone()
            for pos, b_item in enumerate(bins_list[1:], start=1):
                b_long = b_item.long()
                acc3 = (acc3 + torch.roll(b_long[3], shifts=pos % self.active_per_module, dims=0) + pos * 13) % self.bins_per_module
                acc4 = (acc4 + torch.roll(b_long[4], shifts=(pos * 2) % self.active_per_module, dims=0) + pos * 29) % self.bins_per_module

        # Гарантируем ровно 5 уникальных активных бинов в каждом модуле
        for m_idx, acc in ((3, acc3), (4, acc4)):
            uniq: List[int] = []
            for v in (acc if packed is not None else acc.tolist()):
                cand = int(v) % self.bins_per_module
                origin = cand
                while cand in uniq:
                    cand = (cand + 37) % self.bins_per_module
                    if cand == origin:
                        # A custom modulus sharing a divisor with 37 can
                        # exhaust this probe orbit. Never silently remap an
                        # established address or hang on an invalid geometry.
                        raise ValueError("VSA collision probe exhausted its modular orbit")
                uniq.append(cand)
            out_bins[m_idx] = torch.tensor(
                uniq[: self.active_per_module], dtype=torch.long, device=device)

        # Вычисляем композитный VSA-ключ и подаём его на вход HashedCorticalSDREncoder для модулей 5..7
        vsa_hash_key = 0
        sums = ((sum(map(sum, b)) for b in packed) if packed is not None
                else (int(b.long().sum().item()) for b in bins_list))
        for pos, total in enumerate(sums):
            vsa_hash_key = (vsa_hash_key * 1315423911 + total + (pos + 1) * 2654435761) & 0x7FFFFFFF
        hashed_sdr = self.hashed_sdr.encode_tokens(
            torch.tensor([vsa_hash_key % self.vocab_size], dtype=torch.long, device="cpu"), learn=False)[0]
        for m in range(5, self.n_modules):
            m_slice = hashed_sdr[m * self.bins_per_module : (m + 1) * self.bins_per_module]
            out_bins[m] = m_slice.topk(self.active_per_module).indices.long()

        return out_bins

    def _bins_to_sdr(self, bins: torch.Tensor) -> torch.Tensor:
        """Преобразует матрицу активных бинов `[8, 5]` в разреженный 2048-мерный SDR (ровно 40 единиц)."""
        sdr = torch.zeros(self.n_sdr, dtype=torch.float32, device=bins.device)
        global_idx = (bins.long() + self.module_offsets).reshape(-1)
        sdr[global_idx] = 1.0
        return sdr

    def _token_bins(self, token_id: int, *, fallback_tag=None) -> torch.Tensor:
        tid = _exact_nonnegative_id(token_id)
        if 0 <= tid < self.n_base:
            return self.base_active_bins[tid]
        base_leaves = self.decompose_to_base_tokens(tid)
        if any(leaf < 0 or leaf >= self.n_base for leaf in base_leaves):
            return self._unresolved_token_bins(tid, fallback_tag=fallback_tag)
        return self._vsa_bind_bins([self.base_active_bins[leaf] for leaf in base_leaves])

    def encode_token_id(self, token_id: int) -> torch.Tensor:
        """Original sparse SDR of a base, composed or unresolved BPE token."""
        return self._bins_to_sdr(self._token_bins(token_id))

    @torch.no_grad()
    def compile_cortical_table(self, token_ids, *, batched_projection: bool = False) -> torch.Tensor:
        """Read-only compact 64D table without allocating dense token SDRs.

        The fallback tag is derived once from the current base table, never
        cached in live state. Sorted unique global bins give the exact same
        projection indices and per-row sum order as project_token_to_cortex.
        No learned embedding, token alias or altered native inference path.
        Caller must exclusively pause the encoder while compiling.
        """
        tag = self._fallback_tag_bins()
        rows=[]
        # Experimental read-only CPU batch path. Do not silently change the
        # native projection or the default table compiler: FP32 reduction
        # implementation can depend on shapes/backend, so it requires
        # independent byte-level qualification before promotion.
        batch_ok = (batched_projection and type(self.w_proj) is torch.Tensor
                    and self.w_proj.device.type == "cpu" and self.w_proj.dtype == torch.float32
                    and self.w_proj.layout == torch.strided and self.w_proj.is_contiguous()
                    and self.w_proj.shape == (self.d_out,self.n_sdr)
                    and 1 <= self.d_out <= 1024 and 1 <= self.active_per_module*self.n_modules <= 128
                    and bool(torch.isfinite(self.w_proj).all()))
        if not batch_ok:
            for token_id in token_ids:
                bins=self._token_bins(token_id,fallback_tag=tag)
                idx=torch.unique((bins.long()+self.module_offsets).reshape(-1),sorted=True)
                rows.append(self.w_proj[:,idx].sum(dim=-1))
            if not rows:
                return self.w_proj.new_empty((0,self.d_out))
            return torch.stack(rows)
        pending = []

        def flush():
            if pending:
                # Bound temporary projection matrix to at most 64×1024×128
                # floats; homogeneous sorted addresses preserve row order.
                indices = torch.stack(pending)
                rows.extend(self.w_proj[:,indices].sum(dim=-1).transpose(0,1).unbind(0))
                pending.clear()

        for token_id in token_ids:
            bins=self._token_bins(token_id,fallback_tag=tag)
            idx=torch.unique((bins.long()+self.module_offsets).reshape(-1),sorted=True)
            if (idx.device.type == "cpu" and idx.numel() == self.active_per_module*self.n_modules):
                pending.append(idx)
                if len(pending) >= 64:
                    flush()
            else:
                flush()
                rows.append(self.w_proj[:,idx].sum(dim=-1))
        flush()
        if not rows:
            return self.w_proj.new_empty((0,self.d_out))
        return torch.stack(rows)

    def compile_harmonic_microzones(self, token_ids, *, dtype=None):
        """Opt-in HMT-64 source capture; not interchangeable with native w_proj.

        Keeps token IDs, sparse addresses and the eight local coordinate
        blocks. Caller must hold a paused/exclusive encoder. Does not change
        the projection, native table, checkpoint or learned router/readouts.
        """
        from .harmonic_microzones import compile_native_tokens

        options = {} if dtype is None else {"dtype": dtype}
        return compile_native_tokens(self, token_ids, **options)

    def decompose_oov_word(self, word: str) -> Dict[str, object]:
        """Разбивает неизвестное (OOV) композитное слово (например, `'cryptodragon'`) на известные
        морфемы словаря GPT-2 (`'crypto'` + `'dragon'`), а затем до базовых BPE-токенов `< 2048`,
        и собирает его 2048-мерный SDR-паттерн через VSA-связывание."""
        clean_w = word.strip()
        prefixed_w = "Ġ" + clean_w if not clean_w.startswith("Ġ") else clean_w

        # Если слово целиком есть в словаре, используем его, иначе жадно выделяем самые длинные морфемы
        sub_morphemes: List[str] = []
        sub_token_ids: List[int] = []
        pos = 0
        target_str = clean_w
        while pos < len(target_str):
            matched_sub = None
            matched_id = None
            for end in range(len(target_str), pos, -1):
                piece = target_str[pos:end]
                # Избегаем тривиального совпадения всего слова, если тестируется составное OOV
                if pos == 0 and end == len(target_str) and piece not in self.vocab and ("Ġ" + piece) not in self.vocab:
                    continue
                cand_g = ("Ġ" + piece) if pos == 0 else piece
                if cand_g in self.vocab:
                    matched_sub = piece
                    matched_id = self.vocab[cand_g]
                    break
                if piece in self.vocab:
                    matched_sub = piece
                    matched_id = self.vocab[piece]
                    break
            if matched_sub is not None and matched_id is not None:
                sub_morphemes.append(matched_sub)
                sub_token_ids.append(int(matched_id))
                pos += len(matched_sub)
            else:
                ch = target_str[pos]
                sub_morphemes.append(ch)
                sub_token_ids.append(int(self.vocab.get(ch, ord(ch) % self.n_base)))
                pos += 1

        # Для каждой найденной морфемы вычисляем её SDR и связываем через VSA
        morpheme_sdrs = [self.encode_token_id(mid) for mid in sub_token_ids]
        morpheme_bins: List[torch.Tensor] = []
        for sdr_m in morpheme_sdrs:
            b_m = torch.zeros(self.n_modules, self.active_per_module, dtype=torch.long)
            for m in range(self.n_modules):
                m_slice = sdr_m[m * self.bins_per_module : (m + 1) * self.bins_per_module]
                b_m[m] = m_slice.topk(self.active_per_module).indices.long()
            morpheme_bins.append(b_m)

        # Композиционное связывание морфем: чтобы составное OOV-слово ("cryptodragon") сохраняло
        # высокое семантическое перекрытие с ОБЕИМИ родительскими морфемами ("crypto" и "dragon"),
        # модули 0..3 наследуют структурные пучки первой морфемы, модули 4..6 — второй морфемы,
        # а модуль 7 содержит их VSA-свёртку (циклический сдвиг)!
        if len(morpheme_bins) >= 2:
            b_first = morpheme_bins[0]
            b_second = morpheme_bins[1]
            comp_bins = torch.zeros(self.n_modules, self.active_per_module, dtype=torch.long)
            comp_bins[0:3] = b_first[0:3]
            comp_bins[3:6] = b_second[3:6]
            comp_bins[6] = (b_first[6] + b_second[6] + 11) % self.bins_per_module
            comp_bins[7] = self._vsa_bind_bins(morpheme_bins)[7]
            # Убираем возможные дубликаты внутри модуля 6
            u6: List[int] = []
            for v in comp_bins[6].tolist():
                c = int(v) % self.bins_per_module
                origin = c
                while c in u6:
                    c = (c + 37) % self.bins_per_module
                    if c == origin:
                        raise ValueError("VSA collision probe exhausted its modular orbit")
                u6.append(c)
            comp_bins[6] = torch.tensor(u6[: self.active_per_module], dtype=torch.long)
            oov_sdr = self._bins_to_sdr(comp_bins)
        else:
            oov_sdr = morpheme_sdrs[0]

        base_leaves_all: List[int] = []
        unresolved_token_ids: List[int] = []
        for mid in sub_token_ids:
            leaves = self.decompose_to_base_tokens(mid)
            base_leaves_all.extend(leaf for leaf in leaves if 0 <= leaf < self.n_base)
            unresolved_token_ids.extend(leaf for leaf in leaves if leaf >= self.n_base)

        overlaps: Dict[str, float] = {}
        for morph_str, morph_sdr in zip(sub_morphemes, morpheme_sdrs):
            ov = float((oov_sdr * morph_sdr).sum().item()) / float(max(1.0, oov_sdr.sum().item()))
            overlaps[morph_str] = round(ov, 4)

        idx_act = torch.nonzero(oov_sdr > 0.0, as_tuple=False).flatten()
        cortical_vec = self.w_proj[:, idx_act].sum(dim=-1) if idx_act.numel() > 0 else torch.zeros(self.d_out)

        return {
            "word": clean_w,
            "is_in_gpt2_vocab": (clean_w in self.vocab or prefixed_w in self.vocab),
            "morphemes": sub_morphemes,
            "morpheme_token_ids": sub_token_ids,
            "base_2048_leaves": base_leaves_all,
            "unresolved_token_ids": sorted(set(unresolved_token_ids)),
            "sdr": oov_sdr,
            "active_neurons": int(oov_sdr.sum().item()),
            "sdr_total_neurons": self.n_sdr,
            "morpheme_sdr_overlaps": overlaps,
            "cortical_vector": cortical_vec,
        }

    def project_token_to_cortex(self, token_id: int) -> torch.Tensor:
        """Проецирует 2048-мерный SDR токена в компактный входной вектор коры `[d_out]`."""
        sdr = self.encode_token_id(token_id)
        idx = torch.nonzero(sdr > 0.0, as_tuple=False).flatten()
        if idx.numel() == 0:
            return torch.zeros(self.d_out, device=self.w_proj.device)
        return self.w_proj[:, idx].sum(dim=-1)

    def memory_footprint_report(self) -> Dict[str, object]:
        """Сравнивает объём памяти композиционного VSA-энкодера с плотной матрицей `[50257, 2048]`."""
        dense_floats = self.vocab_size * self.n_sdr
        dense_bytes = dense_floats * 4  # float32
        static_base_bytes = int(self.base_active_bins.numel() * self.base_active_bins.element_size())
        hashed_weights_bytes = int(self.hashed_sdr.micro_weights.numel() * 4)
        proj_bytes = int(self.w_proj.numel() * 4)
        total_vsa_bytes = static_base_bytes + hashed_weights_bytes + proj_bytes
        return {
            "vocab_size": self.vocab_size,
            "base_static_tokens": self.n_base,
            "dynamic_vsa_tokens": self.vocab_size - self.n_base,
            "dense_matrix_mb": round(dense_bytes / (1024 * 1024), 2),
            "compositional_vsa_kb": round(total_vsa_bytes / 1024, 2),
            "compression_ratio_x": round(dense_bytes / max(1, total_vsa_bytes), 1),
        }

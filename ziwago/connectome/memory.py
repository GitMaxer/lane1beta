"""Эпизодическая память CA3 с апикальной подачей в кору (без подмены логитов слов).

Каждый эпизод хранит ключ (контекстный вектор), содержание (дендритное представление),
сырой текст, источник, метку времени и значимость. При извлечении возвращается
только вектор апикального тока `[D]`, который меняет состояние `role_binding` и
`context_slow` через NMDA-ворота `B(v_a)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class EpisodeEntry:
    episode_id: int
    key: torch.Tensor       # [D], L2-normalized CPU float32
    context: torch.Tensor   # [D], CPU float32
    text: str
    answer: str
    source: str
    timestamp: int
    salience: float = 1.0
    kind: str = "observation"  # observation | correction | dream
    replay_count: int = 0
    supersedes_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "key": self.key.detach().cpu().float(),
            "context": self.context.detach().cpu().float(),
            "text": self.text,
            "answer": self.answer,
            "source": self.source,
            "timestamp": self.timestamp,
            "salience": float(self.salience),
            "kind": self.kind,
            "replay_count": int(self.replay_count),
            "supersedes_id": self.supersedes_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodeEntry":
        return cls(**data)


class ApicalCA3Memory:
    """Ограниченный индекс эпизодов CA3 с честной телеметрией вытеснений и промахов.

    `key` — разреженный вектор дискретного спайкового растра (DG-кодирование `[K]`),
    `context` — дендритный апикальный ток `[D]`, возвращаемый в кору.
    """

    def __init__(self, d_model: int, max_episodes: int = 4096, min_resonance: float = 0.35, key_dim: Optional[int] = None):
        self.d_model = int(d_model)
        self.key_dim = int(key_dim) if key_dim is not None else int(d_model)
        self.max_episodes = int(max_episodes)
        self.min_resonance = float(min_resonance)
        self.episodes: List[EpisodeEntry] = []
        self._next_id = 1
        self.evictions = 0
        self.last_retrieval: Dict[str, Any] = {"status": "empty", "resonance": 0.0, "episode_id": None}

    def __len__(self) -> int:
        return len(self.episodes)

    def clear(self) -> None:
        self.episodes.clear()
        self.evictions = 0
        self.last_retrieval = {"status": "empty", "resonance": 0.0, "episode_id": None}

    def store(
        self,
        key: torch.Tensor,
        context: torch.Tensor,
        *,
        text: str = "",
        answer: str = "",
        source: str = "user",
        timestamp: int = 0,
        salience: float = 1.0,
        kind: str = "observation",
        supersedes_id: Optional[int] = None,
    ) -> EpisodeEntry:
        k_flat = key.detach().cpu().float().reshape(-1)
        if k_flat.numel() not in (self.key_dim, self.d_model):
            raise ValueError(f"Episode key dim {k_flat.numel()} != expected {self.key_dim}")
        k = F.normalize(k_flat, dim=0)
        c = context.detach().cpu().float().reshape(self.d_model).clone()
        if not torch.isfinite(k).all() or not torch.isfinite(c).all():
            raise ValueError("Episode key and context must be finite")
        if k.norm() == 0:
            raise ValueError("Episode key cannot be zero")

        if len(self.episodes) >= self.max_episodes:
            # Вытесняем наименее значимый старый эпизод (не dream-рекомендации — все явно логируем)
            drop_idx = min(range(len(self.episodes)), key=lambda i: (self.episodes[i].salience, self.episodes[i].timestamp))
            self.episodes.pop(drop_idx)
            self.evictions += 1

        ep = EpisodeEntry(
            episode_id=self._next_id,
            key=k,
            context=c,
            text=text,
            answer=answer,
            source=source,
            timestamp=int(timestamp),
            salience=float(salience),
            kind=kind,
            supersedes_id=supersedes_id,
        )
        self._next_id += 1
        self.episodes.append(ep)
        return ep

    def retrieve(
        self,
        query: torch.Tensor,
        *,
        exclude_ids: Optional[set[int]] = None,
        override_episode_id: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Возвращает апикальный контекстный ток `[D]` (ноль, если совпадения ниже порога)."""
        target_dev = device if device is not None else query.device
        zero = torch.zeros(self.d_model, device=target_dev, dtype=dtype)
        if not self.episodes:
            info = {"status": "empty", "resonance": 0.0, "episode_id": None}
            self.last_retrieval = info
            return zero, info

        if override_episode_id is not None:
            for ep in self.episodes:
                if ep.episode_id == override_episode_id:
                    info = {
                        "status": "override",
                        "resonance": 1.0,
                        "episode_id": ep.episode_id,
                        "source": ep.source,
                        "kind": ep.kind,
                    }
                    self.last_retrieval = info
                    return ep.context.to(device=target_dev, dtype=dtype), info
            info = {"status": "override_missing", "resonance": 0.0, "episode_id": None}
            self.last_retrieval = info
            return zero, info

        q_flat = query.detach().cpu().float().reshape(-1)
        if q_flat.numel() not in (self.key_dim, self.d_model):
            info = {"status": "invalid_query_dim", "resonance": 0.0, "episode_id": None}
            self.last_retrieval = info
            return zero, info
        q = F.normalize(q_flat, dim=0)
        if q.norm() == 0 or not torch.isfinite(q).all():
            info = {"status": "invalid_query", "resonance": 0.0, "episode_id": None}
            self.last_retrieval = info
            return zero, info

        best_score = -1.0
        best_ep: Optional[EpisodeEntry] = None
        for ep in self.episodes:
            if ep.kind == "dream":
                # Воображаемые REM-рекомбинации никогда не подменяют факты
                continue
            if exclude_ids and ep.episode_id in exclude_ids:
                continue
            if ep.key.numel() != q.numel():
                continue
            score = float(torch.dot(q, ep.key))
            if score > best_score:
                best_score = score
                best_ep = ep

        if best_ep is None or best_score < self.min_resonance:
            info = {
                "status": "below_threshold",
                "resonance": max(0.0, best_score),
                "episode_id": None,
            }
            self.last_retrieval = info
            return zero, info

        # Плавная рампа резонанса без резкого скачка
        gate = (best_score - self.min_resonance) / max(1e-6, 1.0 - self.min_resonance)
        vec = (gate * best_ep.context).to(device=target_dev, dtype=dtype)
        info = {
            "status": "recalled",
            "resonance": best_score,
            "gate": gate,
            "episode_id": best_ep.episode_id,
            "source": best_ep.source,
            "kind": best_ep.kind,
            "text_preview": best_ep.text[:80],
        }
        self.last_retrieval = info
        return vec, info

    def state_dict(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "key_dim": self.key_dim,
            "max_episodes": self.max_episodes,
            "min_resonance": self.min_resonance,
            "next_id": self._next_id,
            "evictions": self.evictions,
            "episodes": [ep.to_dict() for ep in self.episodes],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.d_model = int(state["d_model"])
        self.key_dim = int(state.get("key_dim", self.d_model))
        self.max_episodes = int(state["max_episodes"])
        self.min_resonance = float(state["min_resonance"])
        self._next_id = int(state["next_id"])
        self.evictions = int(state.get("evictions", 0))
        self.episodes = [EpisodeEntry.from_dict(d) for d in state.get("episodes", [])]

"""Структуры данных диалоговых корпусов (слой app/data, ARCHITECTURE_MAPPING §7).

Выделено из монолита v14 (`train_ziwago_v14_pure_synaptic_dialogue.py`), этап 4c.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import List


@dataclass
class TokenizedDialogPair:
    """One encoded supervised pair.

    ``quality_reward_hint`` is a nonnegative reward/gain hint, not a probability;
    values above 1 are intentional for curriculum and explicit teaching bursts.
    """

    source_dataset: str
    stimulus_ids: List[int]
    response_ids: List[int]
    quality_reward_hint: float = 1.0
    split: str = "train"
    # A bounded language window may cover only part of a source answer.
    # The final window alone owns EOS. A continuation has no new reply onset.
    is_continuation: bool = False
    is_final: bool = True
    # Optional source provenance. Does not participate in decoder token IDs.
    event_address: dict | None = None

    def __post_init__(self) -> None:
        if type(self.is_continuation) is not bool or type(self.is_final) is not bool:
            raise TypeError("Window boundaries must be boolean")
        if not isinstance(self.source_dataset, str) or not self.source_dataset.strip():
            raise ValueError("source_dataset must be a nonempty string.")
        if not isinstance(self.split, str) or self.split not in {"train", "valid", "test"}:
            raise ValueError("split must be one of 'train', 'valid', or 'test'.")
        for field_name in ("stimulus_ids", "response_ids"):
            ids = getattr(self, field_name)
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"{field_name} must be a nonempty list of token IDs.")
            if any(not isinstance(token_id, int) or isinstance(token_id, bool)
                   or token_id < 0 for token_id in ids):
                raise ValueError(f"{field_name} must contain nonnegative integer token IDs.")
        reward = self.quality_reward_hint
        if isinstance(reward, bool) or not isinstance(reward, Real):
            raise ValueError("quality_reward_hint must be a finite nonnegative number.")
        reward = float(reward)
        if not math.isfinite(reward) or reward < 0.0:
            raise ValueError("quality_reward_hint must be a finite nonnegative number.")
        self.quality_reward_hint = reward

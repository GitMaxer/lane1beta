"""Contracts for the exploratory native pilot, not model-quality tests."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'probes'))
from amnl_lexicon import Lexicon
from amnl_native_pilot import collision_summary, mapped, recall, signature


def test_native_mapping_uses_existing_composite_else_bytes():
    lex = Lexicon()
    composite = lex.add(list(b'abc'))
    byte_ids = list(range(1000, 1256))
    assert mapped([composite], lex, {b'abc': 7}, byte_ids) == [7]
    assert mapped([composite], lex, {}, byte_ids) == [1097, 1098, 1099]


def test_collision_metric_excludes_silence_and_same_source():
    rows = [dict(raw='a', ca3='same'), dict(raw='b', ca3='same'),
            dict(raw='c', ca3=None), dict(raw='a', ca3='different')]
    result = collision_summary(rows, 'ca3')
    assert result == dict(available_cases=3, total_cases=4, eligible_pairs=2, exact_equal_pairs=1)
    assert signature(torch.zeros(5)) is None
    assert signature(torch.tensor([float('nan')])) is None
    assert signature(torch.tensor([-0., 1.])) == signature(torch.tensor([0., 1.]))


def test_ca3_recall_requires_unique_best_match():
    class Identity:
        def ca3_retrieve(self, cue):
            return cue
    distinct = recall(Identity(), [torch.tensor([1., 0.]), torch.tensor([0., 1.])])
    assert distinct['strict_top1_correct'] == 2 and distinct['tied_queries'] == 0
    class Constant:
        def ca3_retrieve(self, cue):
            return torch.ones_like(cue)
    tied = recall(Constant(), [torch.tensor([1., 0.]), torch.tensor([0., 1.])])
    assert tied['strict_top1_correct'] == 0 and tied['tied_queries'] == 2

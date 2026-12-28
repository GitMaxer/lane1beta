"""Finite external AST inputs can still materialize invalid native arithmetic."""
import math
import pytest
import torch
from ziwago.config import AttentionSchemaCfg
from ziwago.consciousness.attention_schema import AttentionSchema


def _snapshot(owner):
    tensors = {k: (v, v.data_ptr(), v._version, v.clone())
               for k, v in vars(owner).items() if isinstance(v, torch.Tensor)}
    scalars = {k: v for k, v in vars(owner).items()
               if k not in tensors and k != "cfg"}
    return tensors, scalars


def _assert_unchanged(owner, snapshot):
    tensors, scalars = snapshot
    assert {k: v for k, v in vars(owner).items()
            if k not in tensors and k != "cfg"} == scalars
    for k, (old, ptr, ver, value) in tensors.items():
        now = getattr(owner, k)
        assert now is old and now.data_ptr() == ptr and now._version == ver
        assert torch.equal(now.view(torch.uint8), value.view(torch.uint8))


@pytest.mark.parametrize("case", ["projection", "spread", "alpha", "margin", "weight"])
def test_derived_nonfinite_admission_is_local_and_retry_safe(case):
    ast = AttentionSchema(AttentionSchemaCfg(d_schema=8), seed=71)
    ref = AttentionSchema(AttentionSchemaCfg(d_schema=8), seed=71)
    args = (.3, .2, .4, .7)
    kwargs = {"learn": False}
    if case in ("projection", "spread"):
        ast.w_pred.zero_()
        ast.w_pred[0, 0] = torch.finfo(torch.float32).max
        ast.w_pred[1, 0] = -torch.finfo(torch.float32).max
        args = (10. if case == "projection" else 5., 0., 0., 0.)
    elif case == "alpha":
        ast.cfg.alpha_ast = float("nan")
    elif case == "margin":
        ast.competition_margin = 1e308
    elif case == "weight":
        ast.cfg.lr = 1e308
        kwargs = {"actual_focus": 2, "learn": True}
    before = _snapshot(ast)
    with pytest.raises(ValueError, match="AST .*finite"):
        ast.step(*args, **kwargs)
    _assert_unchanged(ast, before)
    # Fix only the malformed control/weight configuration, then retry from
    # the exact retained dynamic owner and compare with a fresh valid control.
    ast.w_pred.copy_(ref.w_pred)
    ast.cfg.alpha_ast = ref.cfg.alpha_ast
    ast.competition_margin = ref.competition_margin
    ast.cfg.lr = ref.cfg.lr
    out = ast.step(.32, .15, .4, .6, **kwargs)
    ref_out = ref.step(.32, .15, .4, .6, **kwargs)
    assert out.report == ref_out.report
    for k, v in vars(ref).items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(getattr(ast, k).view(torch.uint8), v.view(torch.uint8))
    assert math.isfinite(out.expected_accuracy)


def test_finite_accepted_learning_retains_weight_and_single_version_increment():
    ast = AttentionSchema(AttentionSchemaCfg(d_schema=8), seed=71)
    before = ast.w_pred
    version = before._version
    ast.step(.3, .2, .4, .7, learn=True, actual_focus=4)
    assert ast.w_pred is before and ast.w_pred._version == version + 1
    ast.step(.3, .2, .4, .7, learn=True, actual_focus=None)
    assert ast.w_pred is before and ast.w_pred._version == version + 1

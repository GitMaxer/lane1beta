import pytest
import torch

from ziwago.cognition.language.selective_projector import protect


def test_analytical_projection_preserves_margin_and_has_no_orthogonal_shift():
    # One feature vector: proposed changes column 0's logit by -2.  The
    # minimum correction is along x, so its orthogonal component stays zero.
    previous = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    proposed = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    features = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    labels = torch.tensor([0], dtype=torch.int64)

    result, _ = protect(previous, proposed, features, labels)

    # Both columns can move. The closest point on u - v = 2 is (1, -1).
    torch.testing.assert_close(result[:, 0], torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert result[1, 0] == proposed[1, 0]
    assert result[:, 1].tolist() == [-1.,1.]
    assert (features @ result[:, :2])[0, 0] - (features @ result[:, :2])[0, 1] >= 2.0


def test_protects_old_winner_from_new_competitor():
    previous = torch.tensor([[2.,0.], [0.,1.]])
    proposed = torch.tensor([[1.,-3.,2.5], [0.,0.,0.]])
    features = torch.tensor([[1.0, 0.0]])
    labels = torch.tensor([0], dtype=torch.int64)

    result, _ = protect(previous, proposed, features, labels)

    assert result[0, 0] - result[0, 2] >= 2.0 - 1e-6
    assert result[:,1].equal(proposed[:,1])


def test_returns_proposed_bitwise_when_no_valid_strict_old_winner():
    previous = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    proposed = torch.tensor([[3.0, -2.0, 8.0], [4.0, 5.0, 6.0]])
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([0, 0, 0], dtype=torch.int64)  # tie, wrong, tie

    result, _ = protect(previous, proposed, features, labels)

    assert result.equal(proposed)


def test_does_not_mutate_inputs():
    previous = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    proposed = torch.tensor([[0.0, 0.0, 3.0], [0.0, 1.0, 4.0]])
    features = torch.tensor([[1.0, 0.0]])
    labels = torch.tensor([0], dtype=torch.int64)
    originals = [x.clone() for x in (previous, proposed, features, labels)]

    protect(previous, proposed, features, labels)

    for actual, expected in zip((previous, proposed, features, labels), originals):
        assert actual.equal(expected)


@pytest.mark.parametrize(
    "previous,proposed,features,labels",
    [
        (torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(1, 3), torch.tensor([0])),
        (torch.zeros(2, 2), torch.zeros(2, 1), torch.zeros(1, 2), torch.tensor([0])),
        (torch.zeros(2, 2), torch.zeros(2, 3), torch.zeros(1, 2), torch.zeros(2, dtype=torch.int64)),
        (torch.zeros(2, 2), torch.zeros(2, 3, dtype=torch.float64), torch.zeros(1, 2), torch.tensor([0])),
    ],
)
def test_rejects_invalid_shapes_and_dtype(previous, proposed, features, labels):
    with pytest.raises(ValueError):
        protect(previous, proposed, features, labels)


@pytest.mark.parametrize("which", ["previous", "proposed", "features"])
def test_rejects_non_finite_tensors(which):
    tensors = {
        "previous": torch.tensor([[float("nan"), 0.], [0.0, 0.]]),
        "proposed": torch.tensor([[float("inf"), 0.0], [0.0, 1.0]]),
        "features": torch.tensor([[float("nan"), 0.0]]),
    }
    previous = torch.tensor([[1.0,0.0], [0.0,1.0]])
    proposed = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    features = torch.tensor([[1.0, 0.0]])
    {"previous": previous, "proposed": proposed, "features": features}[which].copy_(tensors[which])

    with pytest.raises(ValueError):
        protect(previous, proposed, features, torch.tensor([0]))


@pytest.mark.parametrize("labels", [torch.tensor([-1]), torch.tensor([2])])
def test_rejects_out_of_range_label_indices(labels):
    previous = torch.tensor([[1.0,0.0], [0.0,1.0]])
    proposed = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    features = torch.tensor([[1.0, 0.0]])

    with pytest.raises(ValueError):
        protect(previous, proposed, features, labels)


def test_retention_survives_resume_with_appended_column_and_repeat_commit_is_identical():
    from ziwago.cognition.language.local_projector import LocalProjector

    class Loop:
        d_features = 2
        token_ids = (10, 20, 30)
        w_projector = torch.zeros(2, 3, dtype=torch.float32)

    loop = Loop()
    acc = LocalProjector(2, (10, 20))
    acc.gram.copy_(torch.eye(2, dtype=torch.float64) * 3)
    acc.cross.copy_(torch.tensor([[2.0, -2.0], [1.0, -1.0]], dtype=torch.float64))
    acc.counts.fill_(2)
    old_weights = torch.tensor([[2.0, -2.0], [1.0, -1.0]])
    features = torch.tensor([[1.0, 0.0]])
    acc.retain(old_weights, (10, 20), features, torch.tensor([10]))
    state = acc.state_dict()

    # Saved retention owns its tensors; mutating the live accumulator cannot
    # alter the serialized state.
    acc.retention["x"].zero_()
    assert state["retention"]["x"].equal(features)
    resumed = LocalProjector.resume(loop, state)
    resumed.gram.copy_(torch.eye(2, dtype=torch.float64) * 3)
    resumed.cross.copy_(torch.tensor([[2.0, -2.0, 0.0], [1.0, -1.0, 0.0]], dtype=torch.float64))
    resumed.counts.copy_(torch.tensor([2, 2, 2]))
    resumed.commit(loop)
    committed = loop.w_projector.clone()
    resumed.commit(loop)
    assert loop.w_projector.equal(committed)
    assert loop.w_projector.shape == (2, 3)


def test_resume_rejects_corrupted_retention_and_wrong_old_id_prefix():
    from ziwago.cognition.language.local_projector import LocalProjector

    class Loop:
        d_features = 2
        token_ids = (10, 20, 30)

    loop = Loop()
    acc = LocalProjector(2, (10, 20))
    acc.counts.fill_(1)
    acc.retain(torch.tensor([[2.0, 0.0], [0.0, 1.0]]), (10, 20),
               torch.tensor([[1.0, 0.0]]), torch.tensor([10]))
    state = acc.state_dict()
    broken = dict(state)
    broken["retention"] = dict(state["retention"])
    broken["retention"]["floor"] = torch.tensor([float("nan")], dtype=torch.float64)
    with pytest.raises(ValueError):
        LocalProjector.resume(loop, broken)

    wrong = LocalProjector(2, (10, 99, 30))
    with pytest.raises(ValueError):
        wrong.retain(torch.tensor([[2.0, 0.0], [0.0, 1.0]]), (10, 20),
                     torch.tensor([[1.0, 0.0]]), torch.tensor([10]))


def test_joint_constraints_allow_inactive_competitors_and_preserve_column_sum():
    old=torch.eye(3,dtype=torch.float64)
    free=-old
    x=torch.tensor([[1.,.1,0.],[.2,1.,.1],[.1,0.,1.]],dtype=old.dtype)
    y=torch.arange(3)
    result,info=protect(old,free,x,y)
    torch.testing.assert_close(result.sum(1),free.sum(1))
    logits=x@result
    assert info["flips_before"]==3 and info["flips_after"]==0 and info["sweeps"]>1
    torch.testing.assert_close(logits.argmax(dim=1),y)
    fixed,_=protect(old,old.clone(),x,y)
    assert torch.equal(fixed,old)
    with pytest.raises(RuntimeError,match="Unfinished"):
        protect(old,free,x,y,max_sweeps=1)


def test_native_tie_does_not_turn_into_strict_evidence_in_double():
    x=torch.ones((1,2))
    y=torch.tensor([0])
    tied=torch.tensor([[1.,1.],[2.**-26,0.]])
    assert (x[0]@tied).unique().numel()==1
    assert (x[0].double()@tied.double()).unique().numel()==2
    result,telemetry=protect(tied,-tied,x,y)
    assert telemetry["eligible"]==0 and torch.equal(result,-tied)
    strict=torch.tensor([[0.,0.],[2.**-26,0.]])
    with pytest.raises(RuntimeError,match="decoder precision"):
        protect(strict,tied,x,y)


def test_empty_batch_is_a_measured_noop():
    old=torch.eye(2)
    new=torch.zeros(2,3)
    out,info=protect(old,new,torch.empty(0,2),torch.empty(0,dtype=torch.long))
    assert info["observed"]==info["eligible"]==0 and torch.equal(out,new)

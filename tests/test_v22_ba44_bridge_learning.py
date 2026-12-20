import torch
import torch.nn.functional as F

from ziwago.cognition.language.syntax import BA44AttractorSyntaxBridge


def test_bridge_learning_uses_external_label_and_changes_only_labeled_column():
    bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=1444)
    pole1 = F.normalize(torch.randn(64, generator=torch.Generator().manual_seed(1)), dim=0)
    pole2 = F.normalize(torch.randn(64, generator=torch.Generator().manual_seed(2)), dim=0)
    stimulus = F.normalize(torch.randn(64, generator=torch.Generator().manual_seed(3)), dim=0)
    externally_labeled_connector = 2
    before = bridge.w_ba44_bridge.clone()
    before_cos = torch.dot(
        bridge._bridge_input(pole1, pole2, stimulus),
        before[:, externally_labeled_connector],
    )

    result = bridge.learn_bridge_transition(
        pole1,
        pole2,
        stimulus,
        connector_idx=externally_labeled_connector,
    )

    after = bridge.w_ba44_bridge
    after_cos = torch.dot(
        bridge._bridge_input(pole1, pole2, stimulus),
        after[:, externally_labeled_connector],
    )
    assert not torch.allclose(before[:, externally_labeled_connector], after[:, externally_labeled_connector])
    assert torch.allclose(before[:, :2], after[:, :2])
    assert torch.allclose(before[:, 3:], after[:, 3:])
    assert after_cos > before_cos
    assert result["learn_events"] == 1
    assert result["production_connection"] == "observed_training_text"
    assert result["supervision_source"] == "externally_supplied_connector_label"

    telemetry = bridge.bridge_learning_telemetry()
    connector = telemetry["connectors"][externally_labeled_connector]
    assert connector["learn_events"] == 1
    assert connector["last_cos"] == result["cos_after"]


def test_observed_training_transition_requires_connector_and_both_contexts():
    bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=1444)
    bridge.connector_trigger_id_sets = {2: {7}}
    vectors = torch.eye(64)
    before = bridge.w_ba44_bridge.clone()
    for ids in ([1, 3], [7, 3], [1, 7]):
        assert bridge.learn_observed_transitions(vectors[0], ids, vectors.__getitem__)["updates"] == 0
    torch.testing.assert_close(before, bridge.w_ba44_bridge)
    result = bridge.learn_observed_transitions(vectors[0], [1, 7, 3], vectors.__getitem__)
    assert result["updates"] == 1
    assert result["examples"][0]["supervision_source"] == "gold_train_connector_surface"
    assert (before != bridge.w_ba44_bridge).any(0).nonzero().flatten().tolist() == [2]

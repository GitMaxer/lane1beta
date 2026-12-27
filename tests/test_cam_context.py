"""Small CPU controls for opt-in CAM context reference operators."""
from dataclasses import replace
from types import SimpleNamespace
import copy

import numpy as np
import pytest

from tools.probes.cam_research.cam_context import (
    CueSource, mix_pre_mesh_cues, mix_native_context_cues, native_episode_provenance,
    FactKey, FactVersion, VersionLedger, context_modular_weights, mixed_context_weights,
    AddressPair, fit_stable_address_alignment, evaluate_alignment, capture_dht_address,
    role_address_id, LagResponse, LagObservation, matched_lag_response,
    cross_lag_geometry, linear_cross_lag_responses,
)


def test_weighted_sources_conflicting_duplicate_lineage_and_unknown_status():
    q = np.array([4., 0.])
    c = np.array([0., 1.])
    single = mix_pre_mesh_cues(q, None, [CueSource("episode", c, .2, ("id",))])
    dup = mix_pre_mesh_cues(q, None, [
        CueSource("episode", c, .2, ("id",)),
        CueSource("tdr", c, .2, ("id",)),
        CueSource("missing", None, 1),
        CueSource("zero", np.zeros(2), 1),
        CueSource("disabled", c, 0),
    ])
    np.testing.assert_array_equal(single.raw_sum, dup.raw_sum)
    assert dup.groups == (("episode", "tdr"),)
    assert dup.group_budgets == (.2,)
    assert dict(dup.source_status) == {
        "disabled": "disabled", "episode": "active", "missing": "missing",
        "prefix": "missing", "query": "active", "tdr": "active", "zero": "zero",
    }
    independent = mix_pre_mesh_cues(q, None, [
        CueSource("episode", c, .2, ("id",)), CueSource("tdr", c, .2, ("id",)),
    ], group_provenance=False)
    assert independent.raw_sum[1] == pytest.approx(.4)
    capped_sum = mix_pre_mesh_cues(q, None, [
        CueSource("episode", c, .7, ("id",)), CueSource("tdr", c, .7, ("id",)),
    ], group_budget="sum_cap")
    assert capped_sum.raw_sum[1] == pytest.approx(1)
    disagreement = mix_pre_mesh_cues(q, None, [
        CueSource("a", c, .5, ("a",)),
        CueSource("b", -c, .5, ("a", "b")),
        CueSource("c", c, .5, ("b",)),
    ])
    assert disagreement.groups == (("a", "b", "c"),)
    assert disagreement.raw_sum[1] == pytest.approx(.5 / 3)
    assert np.array_equal(q, [4., 0.]) and np.array_equal(c, [0., 1.])
    with pytest.raises(ValueError):
        dup.cue.setflags(write=True)


def test_missing_provenance_groups_and_cancellation_remain_visible():
    mix = mix_pre_mesh_cues([0., 0.], None, [
        CueSource("a", [1., 0.], 1),
        CueSource("b", [-1., 0.], 1),
        CueSource("known", [0., 1.], .1, ("independent",)),
    ])
    assert mix.groups == (("a", "b"), ("known",))
    assert mix.missing_provenance == ("a", "b")
    assert mix.cancellation_ratio == pytest.approx(.1 / 1.1)
    np.testing.assert_array_equal(mix.cue, [0., 1.])
    all_missing = mix_pre_mesh_cues([0., 0.], None, [])
    assert all_missing.cancellation_ratio is None
    np.testing.assert_array_equal(all_missing.cue, [0., 0.])


@pytest.mark.parametrize("source", [
    CueSource("query", [1., 0.], 1),
    CueSource("bad", [1.], 1),
    CueSource("bad", [np.nan, 0.], 1),
    CueSource("bad", [1., 0.], -1),
    CueSource("bad", [1., 0.], True),
    CueSource("bad", [1., 0.], 1, ("same", "same")),
    CueSource("bad", [2., 0.], 1, preserve_amplitude=True),
])
def test_bad_cue_rejected(source):
    with pytest.raises(ValueError):
        mix_pre_mesh_cues([1., 0.], None, [source])


def test_native_adapter_keeps_ca3_resonance_omits_query_fallback():
    torch = pytest.importorskip("torch")
    q = torch.tensor([1., 0.], requires_grad=True)
    ca3 = torch.tensor([0., .1])
    zeros = torch.zeros(2)
    all_one = dict.fromkeys(("readout", "tdr", "episodic", "ca3"), 1.)
    actual = mix_native_context_cues(q, q, prefix_present=False,
                                    readout=zeros, episodic=None, tdr=zeros, ca3=ca3,
                                    weights=all_one)
    np.testing.assert_allclose(actual.raw_sum, [1., .1], atol=1e-8)
    np.testing.assert_allclose(actual.cue, [1., .1] / np.linalg.norm([1., .1]), atol=1e-8)
    assert q.grad is None and torch.equal(ca3, torch.tensor([0., .1]))
    emitted = mix_native_context_cues(q, q, prefix_present=True,
                                     readout=zeros, episodic=None, tdr=zeros, ca3=ca3,
                                     weights=all_one)
    np.testing.assert_allclose(emitted.raw_sum, [2., .1], atol=1e-8)


def test_native_provenance_links_only_observed_pool_c_and_rejects_teacher():
    assert native_episode_provenance("owner", episodic_receipt={
        "mesh_source_episode_ids": [2, 1],
    }, tdr_report={"forced_target": 0, "pool_c_selected": 1}) == {
        "episodic": ("dht:owner:1", "dht:owner:2"),
        "tdr": ("dht:owner:1", "dht:owner:2"),
    }
    assert native_episode_provenance("owner", episodic_receipt={
        "mesh_source_episode_ids": [2],
    }, tdr_report={"forced_target": 0, "pool_c_selected": 0})["tdr"] == ()
    for report in ({"forced_target": 1, "pool_c_selected": 1},
                   {"pool_c_selected": 1},
                   {"forced_target": 0, "decoder_whitelist": True},
                   {"forced_target": 0, "reserved_requested": [1]}):
        with pytest.raises(ValueError):
            native_episode_provenance("owner", episodic_receipt={}, tdr_report=report)


KEY = FactKey("sample", "location", "scope")


def version(rid, val, acquired, start, end=None, supersedes=(), key=KEY):
    return FactVersion(rid, key, val, acquired, start, end, "source:" + rid, supersedes)


def test_bitemporal_history_and_acquisition_cutoff():
    a = version("a", "A", 10, 0)
    b = version("b", "B", 25, 20, supersedes=("a",))
    c = version("c", "C", 40, 35, supersedes=("b",))
    old = VersionLedger((a,))
    ledger = old.append(b).append(c)
    assert old.query(KEY, valid_at=50, known_at=50).value == "A"
    assert ledger.query(KEY, valid_at=30, known_at=24).value == "A"
    assert ledger.query(KEY, valid_at=30, known_at=25).value == "B"
    assert ledger.query(KEY, valid_at=19, known_at=50).value == "A"
    assert ledger.query(KEY, valid_at=36, known_at=50).supporting_records == ("c",)
    assert ledger.query(KEY, valid_at=30, known_at=50).value == "B"
    assert ledger.query(KEY, valid_at=30, known_at=9).reason == "no_acquired_evidence"
    assert ledger.query(KEY, valid_at=-1, known_at=50).reason == "no_applicable_validity"


def test_version_conflict_explicit_unknown_and_half_open_interval():
    a = version("a", "A", 0, 0, 10)
    b = version("b", "B", 2, 10, 20)
    contradiction = version("c", "C", 3, 10, 20)
    unknown = version("u", None, 4, 20, 30)
    ledger = VersionLedger((a, b, contradiction, unknown))
    assert ledger.query(KEY, valid_at=9, known_at=10).value == "A"
    res = ledger.query(KEY, valid_at=10, known_at=10)
    assert res.status == "conflict" and res.value is None and res.conflicting_values == ("B", "C")
    assert ledger.query(KEY, valid_at=20, known_at=10).reason == "explicit_unknown"
    assert ledger.query(KEY, valid_at=30, known_at=10).reason == "no_applicable_validity"
    mixed = ledger.append(version("new", "D", 5, 20, 30))
    assert mixed.query(KEY, valid_at=20, known_at=10).status == "conflict"


def test_version_rejects_invalid_lineage_and_exact_integer_time():
    a = version("a", "A", 10, 0)
    ledger = VersionLedger((a,))
    with pytest.raises(ValueError):
        ledger.append(version("a", "B", 11, 0))
    with pytest.raises(ValueError):
        ledger.append(version("b", "B", 9, 0))
    with pytest.raises(ValueError):
        ledger.append(version("b", "B", 11, 0, supersedes=("missing",)))
    with pytest.raises(ValueError):
        ledger.append(version("b", "B", 11, 0, supersedes=("a",),
                              key=FactKey("other", "location", "scope")))
    with pytest.raises(ValueError):
        version("bad", "B", 0, 1, 1)
    with pytest.raises(ValueError):
        version("bad", "B", True, 0)
    t = 2**53
    ledger = VersionLedger((version("a", "A", t, 0),
                            version("b", "B", t+1, 0, supersedes=("a",))))
    assert ledger.query(KEY, valid_at=0, known_at=t).value == "A"
    assert ledger.query(KEY, valid_at=0, known_at=t+1).value == "B"
    np_clock = VersionLedger((version("a", "A", np.int64(t), 0),
                              version("b", "B", np.int64(t+1), 0, supersedes=("a",))))
    assert np_clock.query(KEY, valid_at=0, known_at=np.float64(t)).value == "A"


def test_context_masks_do_not_double_count_shared_and_mixtures():
    base = np.array([[1., -2.], [3., 4.]])
    shared = np.array([[.25, 0.], [0., -.5]])
    np.testing.assert_array_equal(context_modular_weights(base, [1, 1], shared=shared), base)
    np.testing.assert_array_equal(context_modular_weights(base, [0, 0], shared=shared), shared)
    result = context_modular_weights(base, [1, 0], shared=shared)
    np.testing.assert_array_equal(result, [[1., 0.], [0., -.5]])
    mix = mixed_context_weights(base, [[1, 1], [0, 0]], [.25, .75], shared=shared)
    np.testing.assert_allclose(mix, .25*base + .75*shared)
    assert np.array_equal(base, [[1., -2.], [3., 4.]])
    for mask in ([1., 1.1], [np.nan, 1.], [0.]):
        with pytest.raises(ValueError):
            context_modular_weights(base, mask)
    with pytest.raises(ValueError):
        mixed_context_weights(base, [[1, 1]], [.8])


def test_stable_address_alignment_uses_train_only_and_disjoint_holdout():
    def pair(i, family, old, new):
        return AddressPair(i, i, family, np.array(old), np.array(new))
    train = [pair("id1", "f1", [1., 0.], [0., 1.]),
             pair("id2", "f2", [0., 1.], [1., 0.])]
    cand = fit_stable_address_alignment(train, ridge=1e-6)
    report = evaluate_alignment(cand, [pair("id3", "f3", [2., 3.], [3., 2.])])
    assert report.n == 1 and report.mse_before == 1.0 and report.mse_after < 1e-10
    assert cand.train_error_after < cand.train_error_before
    with pytest.raises(ValueError):
        evaluate_alignment(cand, [pair("id3", "f1", [2., 3.], [3., 2.])])
    with pytest.raises(ValueError):
        evaluate_alignment(cand, [pair("id1", "f3", [2., 3.], [3., 2.])])
    with pytest.raises(ValueError):
        fit_stable_address_alignment([replace(train[0], new_address="moved")])
    with pytest.raises(ValueError):
        cand.transform.setflags(write=True)


def test_dht_address_receipt_native_read_only_and_orphan_codes():
    pytest.importorskip("torch")
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    dht = SBCVSAShardedHippocampus(n_shards=2, n_blocks=8, block_len=8, shard_capacity=2)
    eid = dht.store_composite_episode([tuple(range(8)), tuple(reversed(range(8)))])
    before = copy.deepcopy(dht.__dict__)
    receipt = capture_dht_address(dht, eid, owner_namespace="recipient")
    assert receipt.status == "attested" and len(receipt.address_id) == 64
    assert before == dht.__dict__
    assert receipt == capture_dht_address(dht, eid, owner_namespace="recipient")
    assert receipt != capture_dht_address(dht, eid, owner_namespace="another")
    assert capture_dht_address(dht, eid+1, owner_namespace="recipient").status == "not_live"
    dht.episode_slot_codes.pop(eid)
    assert capture_dht_address(dht, eid, owner_namespace="recipient").status == "unattested_slots"
    dht.episode_slot_codes[eid] = ((0,)*8,)
    with pytest.raises(ValueError):
        capture_dht_address(dht, eid, owner_namespace="recipient")


def test_role_address_pins_manifest_and_tokenizer_not_content():
    kwargs = dict(owner_namespace="recipient", token_id=14, role="AGENT",
                  tokenizer_sha256="b"*64, role_operator_sha256="a"*64)
    aid = role_address_id(**kwargs)
    assert role_address_id(**kwargs) == aid
    assert role_address_id(**dict(kwargs, role="OBJECT")) != aid
    assert role_address_id(**dict(kwargs, tokenizer_sha256="c"*64)) != aid
    with pytest.raises(ValueError):
        role_address_id(**dict(kwargs, role_operator_sha256="unknown"))


def test_lag_geometry_observed_orthogonality_is_not_missing():
    a = LagObservation("owner", "anchor", 4, [1., 0.])
    b = LagObservation("owner", "anchor", 4, [2., 0.])
    measured = matched_lag_response("a", a,b, stimulus_tick=1, amplitude=2.)
    np.testing.assert_array_equal(measured.response, [.5, 0.])
    missing = matched_lag_response("missing", a, replace(b, vector=None),
                                   stimulus_tick=1, amplitude=2.)
    zero = matched_lag_response("zero", a,a, stimulus_tick=1, amplitude=2.)
    result = cross_lag_geometry([measured, missing, zero, LagResponse("orthogonal", 1, [0., 1.])])
    assert result.labels == (("a", 3), ("missing", 3), ("zero", 3), ("orthogonal", 1))
    assert result.status == ("observed", "missing", "zero", "observed")
    assert result.norms[0] == .5 and np.isnan(result.norms[1]) and result.norms[2] == 0.
    assert result.cosine[0, 3] == 0.
    assert np.isnan(result.cosine[0, 1]) and np.isnan(result.cosine[0, 2])
    with pytest.raises(ValueError):
        matched_lag_response("a", a, replace(b, tick=5), stimulus_tick=1, amplitude=2.)
    with pytest.raises(ValueError):
        matched_lag_response("a", a, replace(b, anchor_id="other"), stimulus_tick=1, amplitude=2.)
    with pytest.raises(ValueError):
        matched_lag_response("a", a, b, stimulus_tick=5, amplitude=2.)
    with pytest.raises(ValueError):
        cross_lag_geometry([LagResponse("future", -1, [1., 0.])])


def test_linear_cross_lag_geometry_direct_matrix_control():
    a = np.array([[0., -1.], [1., 0.]])
    res = linear_cross_lag_responses(a, np.eye(2), np.eye(2),
                                    {"a":[1., 0.], "b":[0., 1.]}, [0, 1, 2])
    assert res.cosine[0, 1] == 0. and res.cosine[0, 2] == -1.
    assert res.cosine[1, 3] == 1.
    with pytest.raises(ValueError):
        linear_cross_lag_responses(a, np.eye(2), np.eye(2), {"a":[1., 0.]}, [1025])

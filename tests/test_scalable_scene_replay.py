"""Synthetic replay contracts for scene-continuity event shards."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.partner_trace import counterpart
from ziwago.cognition.language.role_product import fit_product
from tools.scalable_reduce import reencode
from tools.scalable_learning import scene_digest
from test_coincidence_sll import _out


def _loop(seed=61):
    loop = CoincidenceLanguageLoop(
        SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64), seed=seed)
    loop.select_onset_code("scene-continuity")
    loop.role_basis = fit_product(torch.randn(
        6, 2, 64, generator=torch.Generator().manual_seed(seed)))
    loop.partner_gate = torch.zeros(129, dtype=torch.float64)
    loop.partner_gate[-1] = 1.0
    loop.ensure_tokens([101, 102])
    return loop


def _packet(out):
    frames = out.zone_event_frames
    return (torch.cat([f.mesh_activity for f in frames]),
            torch.cat([f.mesh_final_source for f in frames]).int(),
            torch.stack([f.zone_afferents[:, 0, :] for f in frames]),
            torch.stack([f.spikes_by_zone[:, 0, :] for f in frames]) > 0)


def _make_shard():
    loop = _loop()
    episodes = [
        [_out(tick=1, onset=True, afferent_seed=301),
         _out(tick=2, onset=False, afferent_seed=302)],
        [_out(tick=3, onset=True, afferent_seed=401),
         _out(tick=4, onset=False, afferent_seed=402)],
    ]
    rows, prevs, onsets, ticks = [], [], [], []
    for episode in episodes:
        first = episode[0]
        loop.predict(first, [101, 102])
        trace = counterpart(loop.last_features[384:512]).clone()
        rows.append(loop.last_features.clone())
        prevs.append(torch.zeros(64))
        onsets.append(True)
        ticks.append([first.zone_event_frames[0].tick_id] * 2 + [1, 1, 1])
        for out in episode[1:]:
            previous = rows[-1][64:128].clone()
            loop.partner_trace.copy_(trace)
            loop.predict(out, [101, 102])
            rows.append(loop.last_features.clone())
            prevs.append(previous)
            onsets.append(False)
            ticks.append([out.zone_event_frames[0].tick_id] * 2 + [1, 1, 1])

    # Deliberately mix bucket order while keeping each episode onset explicit.
    order = [0, 2, 3, 1]
    packets = [_packet(out) for ep in episodes for out in ep]
    # Reconstruct matching chronological indices independently of bucket order.
    events = []
    for i in order:
        a, s, ff, sp = packets[i]
        events.append((torch.tensor([i]), a.unsqueeze(0), s.unsqueeze(0),
                       ff.unsqueeze(0), sp.unsqueeze(0), prevs[i].unsqueeze(0),
                       torch.tensor([onsets[i]])))
    x = torch.stack(rows)
    scene = {"role_basis": loop.role_basis, "partner_gate": loop.partner_gate}
    basis = dict(cfg=dict(columns=2, width=128, onset_code="scene-continuity"),
                 architecture=loop.SCENE, scene=scene_digest(scene))
    return dict(x=x, fresh=torch.ones(4, dtype=torch.bool),
                ticks=torch.tensor(ticks), events=events,
                receipts=[("a" * 32 + "0" * 32, 0, 0, 0, 2),
                          ("b" * 32 + "0" * 32, 1, 0, 2, 4)],
                plan={"events": True, "mesh": False}, basis=basis,
                E=loop.mesh_vector_encoder.clone(), T=loop.temporal_encoder.clone(),
                scene=scene)


def test_scene_replay_matches_scalar_across_episodes_and_bucket_order():
    shard = _make_shard()
    replayed, error = reencode(shard, torch.device("cpu"))
    torch.testing.assert_close(replayed, shard["x"], atol=2e-6, rtol=2e-5)
    assert error <= 2e-6


@pytest.mark.parametrize("mutation", ["trace", "history", "basis", "onset_history"])
def test_scene_replay_rejects_tampered_shard(mutation):
    shard = deepcopy(_make_shard())
    if mutation == "trace":
        # Replay derives the continuation trace solely from the onset row.
        shard["x"][0, 384:512].zero_()
    elif mutation in ("history","onset_history"):
        i = 2 if mutation=="history" else 1
        event = list(shard["events"][i])
        event[-2] = torch.ones_like(event[-2])
        shard["events"][i] = tuple(event)
    else:
        shard["scene"]["partner_gate"].zero_()
    with pytest.raises((ValueError, AssertionError)):
        reencode(shard, torch.device("cpu"))


def test_capture_profile_pinned_before_actor_creation(tmp_path):
    from tools.scalable_learning import build_actor,digest
    profile=tmp_path/"profile.pt"
    profile.write_bytes(b"first")
    cfg=dict(onset_code="scene-continuity",profile_sha=digest(profile))
    with pytest.raises(ValueError,match="scene-profile"):
        build_actor(cfg)
    with pytest.raises(ValueError,match="scene-profile"):
        build_actor({},profile)
    profile.write_bytes(b"second")
    with pytest.raises(ValueError,match="profile changed"):
        build_actor(cfg,profile)

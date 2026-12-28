"""Detached current-version ancestry reports on the main receiver.

Read stock native votes; do not generate filtered votes or scores. A
selected supporting episode need not be the winner of the native vote.
The result is a diagnostic only, never a generation admission receipt.
"""
from __future__ import annotations

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def observe_version_ancestry(owner, journal, recall, query, prefix, *,
                             semantic_key, valid_at, known_at):
    before = data_sha256(export_runtime_tree(owner))
    plain, plain_status, plain_diag = owner.language_evidence(
        recall, query, prefix, return_diagnostics=True)
    visible, status, diag = owner.language_evidence(
        recall, query, prefix, return_diagnostics=True,
        capture_vote_ancestry=True)
    supporting = diag.pop("vote_owner_episode_ids")
    winning = diag.pop("vote_winning_episode_ids")
    if (plain != visible or plain_status != status or plain_diag != diag
            or data_sha256(export_runtime_tree(owner)) != before):
        raise RuntimeError("native ancestry changed stock owner or votes")
    route = journal.route(semantic_key, valid_at=valid_at, known_at=known_at)
    report = route.report(owner.episodic, list(recall.recalled_episode_ids))
    selected = report["selected_episode_id"]
    positive_tokens = tuple(sorted(t for t, ids in supporting.items()
                                   if selected in ids))
    max_tokens = tuple(sorted(t for t, ids in winning.items()
                              if selected in ids))
    baseline_ids = tuple(sorted({i for ids in supporting.values() for i in ids}))
    if not set(max_tokens) <= set(positive_tokens) <= set(plain):
        raise RuntimeError("invalid native vote ancestry")
    return {
        "route": report, "native_status": status,
        "baseline_positive_ids": baseline_ids,
        "baseline_tokens": tuple(sorted(plain)),
        "selected_support_tokens": positive_tokens,
        "selected_max_tokens": max_tokens,
        "release_permitted": False, "execution_permitted": False,
    }

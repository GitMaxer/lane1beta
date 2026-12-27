"""Bounded reproducible CA3 frontier on real native Hippocampus fixtures."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.probes import cam_native_ca3_frontier as probe


SMALL = dict(width=32, loads=(4,), noises=(.25,), overlaps=(0.,),
             dev_seeds=(17, 29), test_seeds=(53, 61), unknown_count=3)


def test_real_native_frontier_reproducibility_and_exact_scope():
    report = probe.run_frontier(**SMALL, ach=.2, ado=.6, tick=13)
    again = probe.run_frontier(**SMALL, ach=.2, ado=.6, tick=13)
    assert report["status"] == "DIAGNOSTIC_NOT_ACCEPTED"
    assert report["cells"] == again["cells"]
    assert report["protocol"]["g3_executed"] is False
    assert report["protocol"]["language_quality_claimed"] is False
    assert report["protocol"]["physical_ticks_executed"] == 0
    assert report["protocol"]["release_permitted"] is False
    assert report["protocol"]["native_ca3_returns_binary_without_abstention"] is True
    assert report["report_sha256"] == probe._json_digest({k: v for k,v in report.items() if k != "report_sha256"})
    c = report["cells"][0]
    assert c["dev_test_exact_row_overlap"] == 0
    policy = c["fixed_early_selection"]
    assert 0 < policy["step"] < c["native_terminal_iteration"]
    assert set(policy["candidate_steps"]) == set(range(1, c["native_terminal_iteration"]))
    assert policy["dev_cases"] == 8
    assert [r["seed"] for r in c["dev_receipts"]] == [17, 29]
    assert [r["receipt"]["seed"] for r in c["test_rows"]] == [53, 61]
    for r in c["test_rows"]:
        a = r["receipt"]
        assert a["native_terminal_parity"] and a["trajectory_owner_read_only"]
        assert a["actual_noise_bits"] == 8
        assert a["owner_receipt"]["clock_tick"] == 13
        assert a["owner_receipt"]["n_stored"] == 4
        assert a["owner_receipt"]["cfg"]["n_ca3"] == 32
        assert a["native_final_metrics"]["n_steps"] == c["native_terminal_iteration"]
        assert not set(a["known_target_row_ids"]) & set(a["unknown_row_ids"])
        assert len(a["query_row_ids"]) == 7
        assert all(m["known_count"] == 4 and m["unknown_count"] == 3 for m in r["arms"].values())
    for key in ("cue_only", "fixed_early", "native_final"):
        row = c["test_summary"][key]
        assert row["known_count"] == 8 and row["unknown_count"] == 6
        assert row["known_bits"] == 8*32
        assert row["bit_accuracy"] == row["correct_known_bits"]/row["known_bits"]
        assert row["exact_pattern_recall"] == row["exact_known_patterns"]/row["known_count"]
        assert row["unknown_false_admission_rate"] == row["unknown_false_admitted"]/row["unknown_count"]
    assert c["test_summary"]["cue_only"]["bit_accuracy"] == .75
    assert c["test_summary"]["cue_only"]["exact_pattern_recall"] == 0.


def test_policy_fits_before_test_cases_created(monkeypatch):
    events=[]
    original_fixture=probe._fixture
    original_fit=probe.fit_read_window
    original_read=probe.read_at_window
    def fixture(*args, **kwargs):
        events.append(("fixture", kwargs["seed"]))
        return original_fixture(*args, **kwargs)
    def fit(dev_trajectories, dev_targets, **kwargs):
        events.append(("fit", len(dev_targets)))
        assert dev_targets.shape == (8, 32)
        assert dev_trajectories.shape[0] == 8
        return original_fit(dev_trajectories, dev_targets, **kwargs)
    def read(trajectory, policy):
        events.append(("read", policy.dev_cases))
        return original_read(trajectory, policy)
    monkeypatch.setattr(probe, "_fixture", fixture)
    monkeypatch.setattr(probe, "fit_read_window", fit)
    monkeypatch.setattr(probe, "read_at_window", read)
    probe.run_frontier(**SMALL)
    assert events[:3] == [("fixture", 17), ("fixture", 29), ("fit", 8)]
    fit_index = events.index(("fit", 8))
    assert fit_index < events.index(("fixture", 53)) < events.index(("fixture", 61))
    assert all(e[1] == 8 for e in events if e[0] == "read")


def test_cross_split_exact_collision_rejected(monkeypatch):
    orig = probe._fixture
    collision = []
    def fixture(*args, **kwargs):
        r = orig(*args, **kwargs)
        if kwargs["seed"] == 17:
            collision.append(r[4]["known_target_row_ids"][0])
        elif kwargs["seed"] == 53:
            r[4]["query_row_ids"] = (*r[4]["query_row_ids"][:-1], collision[0])
        return r
    monkeypatch.setattr(probe, "_fixture", fixture)
    with pytest.raises(ValueError, match="development/test pattern or cue collision"):
        probe.run_frontier(**SMALL)


def test_target_blind_no_match_diagnostic_is_counted_not_invented_abstention():
    bank=np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    cue=np.array([[1., 0., 0., 0.], [0., 1., 1., 1.], [1., 0., 1., 0.], [0., 1., 0., 1.]])
    # First unknown is incorrectly returned as exact bank item; second is
    # equally close to both and rejected by predeclared .95 threshold.
    binary=np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 0, 1]], bool)
    m=probe._arm_metrics(binary, bank, cue, .95)
    assert m["exact_known_patterns"] == 1
    assert m["known_admitted"] == 2
    assert m["known_unique_correct_admitted"] == 1
    assert m["known_wrong_or_tied_admitted"] == 1
    assert m["unknown_exact_bank_match"] == 1
    assert m["unknown_false_admitted"] == 1
    assert m["unknown_false_admission_rate"] == .5


def test_noise_patterns_nested_and_bank_constant_over_cells():
    r=probe.run_frontier(**{**SMALL, "noises": (.125, .25), "overlaps": (0., .3)})
    cells=r["cells"]
    assert len(cells)==4
    for ov in (0., .3):
        c1,c2=[c for c in cells if c["requested_overlap"]==ov]
        for a,b in zip(c1["test_rows"], c2["test_rows"]):
            x,y=a["receipt"], b["receipt"]
            assert x["bank_sha256"] == y["bank_sha256"]
            assert x["ca3_owner_sha256"] == y["ca3_owner_sha256"]
            assert x["query_sha256"] != y["query_sha256"]
            assert (x["actual_noise_bits"], y["actual_noise_bits"]) == (4,8)
    assert any(row["receipt"]["shared_base_swaps_per_polarity"] is not None
               for c in cells if c["requested_overlap"]>.1 for row in c["test_rows"])


@pytest.mark.parametrize("override,match", [
    ({"test_seeds": (17,53)}, "disjoint"), ({"dev_seeds": (17,17)}, "unique"),
    ({"width": 31}, "even width"), ({"noises": (float('nan'),)}, "noise"),
    ({"overlaps": (1.,)}, "unique known/unknown"), ({"unknown_count": 0}, "unknown_count"),
])
def test_invalid_grid_fails_closed(override, match):
    with pytest.raises(ValueError,match=match):
        probe.run_frontier(**{**SMALL, **override})


def test_cli_creates_fresh_output_and_refuses_overwrite(tmp_path):
    out=tmp_path/"frontier.json"
    cmd=[sys.executable,"-m","tools.probes.cam_native_ca3_frontier","--width","32",
         "--loads","4","--noises",".25","--overlaps","0", "--dev-seeds","17",
         "--test-seeds","53","--unknown-count","3","--out",str(out)]
    proc=subprocess.run(cmd,cwd=probe.ROOT,capture_output=True,text=True,timeout=30)
    assert proc.returncode==0, proc.stderr
    raw=out.read_text(); report=json.loads(raw)
    assert report["provenance"]["source_files_sha256"]
    assert len(report["cells"])==1
    again=subprocess.run(cmd,cwd=probe.ROOT,capture_output=True,text=True,timeout=30)
    assert again.returncode!=0 and "already exists" in again.stderr
    assert out.read_text()==raw

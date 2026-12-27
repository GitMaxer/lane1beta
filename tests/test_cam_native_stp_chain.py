"""Tiny native GenesisSynapse D4 write/read isolation, no production weights."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.probes.cam_native_stp_chain import main, run_stp_chain


def test_native_chain_two_radius_write_read_causal_controls():
    rng_before = torch.get_rng_state().clone()
    r = run_stp_chain(seeds=[17], delay_ticks=[0,8], radius=.02)
    assert r["status"] == "PASS_FIXTURE_MECHANISM_ONLY"
    assert r["summary"]["case_count"] == 2
    assert r["summary"]["paired_radius_count"] == 12
    assert r["summary"]["all_anchor_and_restore_exact"]
    assert r["summary"]["all_resource_block_swap_and_weight_checks_exact"]
    assert r["summary"]["all_arms_same_anchor"]
    assert r["summary"]["disconnected_input_exact_zero"]
    assert r["summary"]["minimum_observed_active_read_secant_linf"] > 1e-3
    assert r["summary"]["max_read_secant_reference_error_linf"] < 1e-4
    assert r["summary"]["max_reference_direct_at_held_read"] == 0.
    assert r["summary"]["max_resource_secant_reference_error_linf"] < 1e-4
    assert not r["release_permitted"] and not r["g3_executed"] and not r["native_learning_rule_improved"]
    assert torch.equal(torch.get_rng_state(), rng_before)
    for case in r["cases"]:
        assert case["anchor_sha256"] == case["original_after_sha256"]
        assert case["baseline_repeat_exact"]
        assert case["restored_clone_exact"]
        assert case["direct_control"]["identical_owner_before_after"]
        assert np.max(np.abs(case["direct_control"]["reference_direct"])) > 1e-3
        for row in case["distributed_write_directions"]:
            assert row["reference_valid"]
            assert row["reference_direct"] == [0.,0.,0.]
            for arm in row["arms"]:
                assert arm["plus_start_sha256"] == arm["minus_start_sha256"] == case["anchor_sha256"]
                assert arm["resource_swap_read_exact"] and arm["resource_blocked_read_exact"]
                assert arm["blocked_plus_nonresource_sha256"] != arm["swapped_plus_nonresource_sha256"]
                assert arm["swapped_plus_nonresource_sha256"] == arm["swapped_minus_nonresource_sha256"]
                if row["direction"] == "disconnected_input":
                    assert arm["native_read_secant"] == [0.,0.,0.]
                    assert arm["native_loss_secant"] == 0.
                else:
                    assert np.count_nonzero(np.abs(arm["native_read_secant"])>1e-5) >= 2
    # Same frozen anchors; state sensitivity decays during additional actual
    # silent elapsed ticks rather than being an alias of same-tick input.
    a,b=r["cases"]
    for ra,rb in zip(a["distributed_write_directions"][:2],b["distributed_write_directions"][:2]):
        assert np.linalg.norm(rb["reference_state"]) < np.linalg.norm(ra["reference_state"])
    # Strict JSON has no implicit NaN or Infinity measurements.
    json.dumps(r,allow_nan=False)


def test_cli_fresh_output_and_bounded_inputs(tmp_path:Path):
    path=tmp_path/"probe.json"
    assert main(["--seeds","23","--delays","1","--output",str(path)])==0
    data=json.loads(path.read_text())
    assert data["schema"]=="cam.native-stp-chain.v1"
    assert data["status"]=="PASS_FIXTURE_MECHANISM_ONLY"
    before=path.read_bytes()
    with pytest.raises(FileExistsError):
        main(["--seeds","23","--delays","1","--output",str(path)])
    assert path.read_bytes()==before
    for kwargs in ({"delay_ticks":[-1]}, {"delay_ticks":[257]}, {"delay_ticks":[1,1]},
                   {"radius":0.}, {"radius":float("nan")}, {"seeds":[True]},
                   {"seeds":list(range(8)),"delay_ticks":list(range(8))}):
        with pytest.raises(ValueError):
            run_stp_chain(**kwargs)

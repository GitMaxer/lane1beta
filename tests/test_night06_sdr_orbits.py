"""Actual sparse address period oracle, not a new codec."""
from tools.probes.nightlab_round06_sdr_orbits import orbit_audit,base_witness


def test_canonical_power_of_two_odd_step_never_repeats_window():
    r=orbit_audit(256,count=128)
    assert r["windows_with_repeated_addresses"]==0
    assert r["actual_deficient_windows"]==0
    assert r["min_active"]==5


def test_non_coprime_custom_stride_exposes_true_activity_deficit():
    r=orbit_audit(12,count=128)
    assert r["windows_with_repeated_addresses"]>0
    assert r["guaranteed_deficient_windows"]>0
    assert r["actual_deficient_windows"]>=r["guaranteed_deficient_windows"]
    assert r["min_active"]<5


def test_custom_base_table_can_fill_unobserved_addresses(tmp_path):
    r=base_witness(tmp_path,12)
    assert r["affected_tokens"]>0 and r["invented_addresses"]>0
    assert r["lost_addresses"]==0 and r["unchanged_owner"]
    assert any(len(x["actual"])<len(x["stored"]) for x in r["examples"])


def test_canonical_base_table_exactly_matches_native_sparse_event(tmp_path):
    r=base_witness(tmp_path,256)
    assert r["affected_tokens"]==r["invented_addresses"]==r["lost_addresses"]==0

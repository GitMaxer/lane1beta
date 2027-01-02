"""Independent post-G46 regressions: no native training or graph expansion."""
from .review import (forged_pin,forged_cal_independence,namespace_and_foreign,namespace_higher,
                     cache_controls,ranked_evidence_control,g41_and_compact_controls)


def test_forged_point_frame_and_query_pin_fail_current_geometry():
    p=forged_pin();assert not p['atlas_digest_same']and not p['requalify_current']and p['hkb_unchanged']
    assert not any(p[k]for k in ('projected_forgery','rank_forgery','g29_forgery','query_side_forgery'))
    assert p['projection_status']!='candidate_only'and p['rank_status']!='candidate_only'and p['g29_status']!='candidate_only'


def test_forged_cal_groups_cannot_become_currently_qualified_map():
    p=forged_cal_independence();assert p['true_status']=='nonindependent_validation_groups'
    assert not p['forged_atlas_digest_same']and not p['requalify_current']and p['hkb_unchanged']
    # align is offline mathematical candidate only; current projection must
    # reject it even if the forged fit numerically looks valid.
    assert p['forged_projection_status']!='candidate_only'


def test_foreign_namespace_ranked_and_higher_paths_refused():
    p=namespace_and_foreign();assert not p['rigid_reference_current']and not p['claims_spoofed_atlas_digest']
    assert [p[k]for k in ('prepare_status','single_status','batch_status')]==['foreign_atlas_namespace']*3
    assert p['actual_foreign_body']['prepare_status']=='foreign_atlas_namespace'and not p['actual_foreign_body']['pins_equal']
    x=namespace_higher();assert all(n==0 for _,n in x['g33_serial_shared'])and x['g39_serial_shared']==['foreign_atlas_namespace']*2 and x['g41']==('foreign_atlas_namespace','foreign_atlas_namespace')


def test_within_call_cache_never_shares_authority_and_ranked_receipt_exact():
    p=cache_controls();assert all(p[k]['exact_all_results']for k in ('base','held','stale'))and p['unaffected_result_exact']
    assert p['base']['statuses']==['candidate_only','unqualified_transform','candidate_only']
    assert p['base']['shared_rebuilds']==2 and p['base']['unshared_rebuilds']==3
    assert p['held']['statuses']==['no_admitted_anchors','unqualified_transform','candidate_only']
    assert p['stale']['statuses']==['stale_support_hkb']*3 and p['stale']['shared_rebuilds']==0
    x=ranked_evidence_control();assert x['single']==x['shared']==['stale_projected_point','partial_overlap_candidate'] and not x['forged_pin_returned']


def test_direct_target_independent_and_compact_is_only_diagnostic():
    p=g41_and_compact_controls();assert p['g41_path_stale']=='unqualified_path_support'and p['independent_direct_observations_exact']and p['wrong_swapped_targets_refused']
    assert p['compact_forged_diagnostic_pin']and not p['compact_execution_permitted']and not p['compact_has_native_lease']

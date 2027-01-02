"""Offline audit receipt invariants, not a current qualification test."""
import json
from pathlib import Path
from .audit import runtime_hash,diff


def test_exact_tree_attribution_and_guard_refusal_receipts():
    p=Path(__file__).parent;a=json.loads((p/'RESULTS.json').read_text());g=json.loads((p/'READONLY_GUARD_RESULTS.json').read_text())
    maps=a['runtime_file_hashes'];assert all(tuple(a['runtime'][k])==runtime_hash(v)for k,v in maps.items())
    assert tuple(a['expected_runtime'])==runtime_hash(maps['reviewed'])
    assert a['expected_historical_runtime']==runtime_hash(maps['history'])[0]
    assert diff(maps['reviewed'],maps['base'])==a['reviewed_to_base']
    assert set(a['reviewed_to_base'])=={'cognition/language/phase_credit.py','cognition/language/trajectory_credit.py'}
    assert all(v['kind']=='added'and v['old']is None for v in a['reviewed_to_base'].values())
    assert not diff(maps['base'],maps['current'])and a['base_ancestor_exit']==0
    assert len(a['guarded_inputs'])==36 and not a['guarded_input_mismatches']
    assert g['reports']['current']['previous_guard_inputs']=='exact_pass'
    assert g['reports']['current']['native_identity']=='unreviewed NKB260 native runtime package/consumer bytes'
    assert g['reports']['reviewed']['native_identity']=='exact_pass'
    assert not g['prepare_called']and not g['source_record_modified']and all(v['no_generated_namespace']for v in g['reports'].values())
    assert not a['source_admission_performed']and not a['execution_permitted']


def test_sealed_evidence_tree_and_consumer_scope_distinct_from_review_admission():
    p=Path(__file__).parent;a=json.loads((p/'RESULTS.json').read_text())
    assert a['manifest_inventory_exact']and a['evidence_manifest_sha']==a['expected_manifest_sha']
    assert len(a['evidence_blob_compare'])==29 and not a['evidence_blob_mismatches']and not a['evidence_base_drift']
    assert len(a['archived_review_consumer_inventory'])==148 and not a['archived_review_consumer_diff_from_base']and not a['archived_review_consumer_inherited_diff_from_reviewed']
    assert a['guard_sha']==a['guard_base_sha']and a['moe_sha']==a['moe_expected']

import os
from pathlib import Path
import pytest
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_revision import run

def test_cold_recursive_revision_and_repin_attack():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    result=run(load_core(p));assert not result['errors'] and result['cold_and_adversarial_pairs']==24
    for row in result['rows']:
        for method in ('generic','specialized'):
            assert row[method]['stale_rejected'] and row[method]['repin_rejected']
        if row['case']=='delete_last_grounding':assert row['expected_before'][0]=='conditional_derived' and row['expected_after']==('unknown',{})
        if row['case']=='delete_one_independent_grounding':assert row['expected_after']==row['expected_before']

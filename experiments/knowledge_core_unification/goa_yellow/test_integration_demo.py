import os
import pytest
from .benchmark_pipeline import load_actual
from .integration_demo import run

def test_public_contract_demo():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('requires exact external HKB core')
    result=run(load_actual(path))
    assert len(result['rows'])==8
    assert result['physical_ticks']==result['hkb_writes']==0
    assert not any(row['execution_permitted'] for row in result['rows'])

def test_extended_current_cognitive_menu():
    from .integration_demo_v2 import run as extended_run
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('requires exact external HKB core')
    result=extended_run(load_actual(path))
    assert len(result['rows'])==21
    assert result['hkb_writes']==result['GOA_physical_ticks']==0
    assert not any(row['execution_permitted'] for row in result['rows'])

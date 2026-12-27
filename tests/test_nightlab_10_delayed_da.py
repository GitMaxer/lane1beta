import pytest
from tools.probes.nightlab_round10_delayed_da import study
@pytest.mark.parametrize('seed',[19,73])
def test_delayed_da_native_local_threshold_and_gate(seed):
    result=study(seed)
    assert result['anchor_sha']==result['restored_sha']
    assert len(result['arms'])==48

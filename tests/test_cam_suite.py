import json
from tools.probes.cam_research.cam_suite import run_reference_suite
from tools.probes.cam_research.__main__ import main
import pytest


def test_reference_portfolio_deterministic_and_never_accepted(tmp_path):
    report=run_reference_suite()
    assert report==run_reference_suite()
    assert set(report['mechanisms'])=={f'D{i}' for i in range(1,13)}
    assert not report['release_permitted'] and report['native_ticks']==0
    assert report['mechanisms']['D4']['finite_difference_max_abs_error']<1e-8
    assert report['mechanisms']['D6']['effective_sum_equal']
    assert report['mechanisms']['D11']['peak_initial_state_gain']>7
    path=tmp_path/'report.json'
    main(['references','--out',str(path)])
    assert json.loads(path.read_text())==json.loads(json.dumps(report,allow_nan=False))
    with pytest.raises(SystemExit):main(['references','--out',str(path)])

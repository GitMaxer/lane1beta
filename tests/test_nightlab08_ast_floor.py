import pytest
from tools.probes.nightlab_round08_ast_floor import study

@pytest.mark.parametrize('seed',[19,73])
def test_ast_uniform_fallback_vs_actual_nonuniform_control(seed):
    r=study(seed);assert r['anchor']==r['restored'];assert r['actual_ticks']==48
    assert r['arms']['repeat']['raw_receipt_sha']==r['baseline']['raw_receipt_sha']
    # Exact first TRN gate with all uniform values; subsequent effects of
    # FP32 router common-mode rounding are measured, not suppressed.
    for name in ('uniform_0','uniform_0.7','uniform_1'):
        assert r['arms'][name]['comparison'][0]['gate_l2']==0.
    control=r['arms']['nonuniform_one_tick']
    assert control['comparison'][0]['gate_l2']>0. and control['comparison'][0]['afferent_l2']>0.
    assert control['prior_span'][0]>0. and all(s==0 for s in control['prior_span'][1:])

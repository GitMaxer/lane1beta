"""Detached PR19 PV surge clamp: true observation, no native activation."""
import pytest
from ziwago.cortex.column import CorticalColumn
from tools.probes.phase7_pv_research import run,scoped_clamp


@pytest.mark.parametrize('bad',[(-1.,1.),(1.,-1.),(float('nan'),1.),(1.,float('inf')),(True,1.)])
def test_scope_rejects_bad_controls_before_install(bad):
    original=CorticalColumn.step
    with pytest.raises(ValueError):
        with scoped_clamp(*bad):pass
    assert CorticalColumn.step is original


def test_scoped_research_restores_method_after_exception():
    original=CorticalColumn.step
    with pytest.raises(RuntimeError,match='forced'):
        with scoped_clamp(1.,1.):
            assert CorticalColumn.step is not original
            raise RuntimeError('forced')
    assert CorticalColumn.step is original


def test_actual_native_below_threshold_byte_parity_and_burst_tradeoff():
    threshold=10.257445240020752 # calibration seed17, frozen for seed71
    literal=run(71,'normal',0.,0.,observe=False,windows=3)
    stock=run(71,'normal',0.,0.,windows=3)
    clamped=run(71,'normal',1.,threshold,windows=3)
    assert stock['eventful']==3 and not any(o['shunt'] for o in clamped['observations'])
    for key in ('initial','final','frame_sha256','score_sha256','selection','atp_delta'):
        assert literal[key]==stock[key]==clamped[key]
    burst=run(71,'burst',0.,0.,windows=3)
    dc=run(71,'burst',.5,0.,windows=3)
    surge=run(71,'burst',1.,threshold,windows=3)
    assert burst['burst_zone_ticks']>0 and burst['eventful']==3
    assert surge['spikes']<burst['spikes'] and surge['eventful']<burst['eventful']
    assert dc['spikes']<burst['spikes']
    assert any(o['shunt']>0 and o['effective_added_gaba']>0 for o in surge['observations'])
    assert all(0<=o['effective_added_gaba']<=5 for o in surge['observations'])


def test_true_eventless_native_control_not_confused_with_low_drive():
    base=run(29,'silent',0.,0.,windows=2)
    surge=run(29,'silent',1.,10.257445240020752,windows=2)
    assert base['spikes']==surge['spikes']==0 and base['eventful']==surge['eventful']==0
    assert base['selection']==surge['selection']==[None,None]
    assert base['final']==surge['final'] and not any(o['shunt'] for o in surge['observations'])

"""Family-heldout signed-direction diagnostics and ordered scope contracts."""
import numpy as np
import pytest

from tools.probes.cam_direction_coherence import coherence,difference

def r(i,f,d,group='train'):
    return dict(pair_id=i,family_id=f,group=group,stages={'x':d})


def test_family_balanced_and_reserve_independent():
    rows=[r('a1','a',[2,0]),r('a2','a',[1,0]),r('b','b',[0,3]),r('f','f',[1,1],'fresh')]
    a=coherence(rows,'x')
    assert a['resultant']==pytest.approx(2**-.5)
    assert a['fit_direction']==pytest.approx([2**-.5,2**-.5])
    assert a['groups']['fresh']['positive']==1
    assert a['groups']['train']['positive']==0 # both axes orthogonal under LOFO.
    b=coherence(rows[:-1]+[r('f','f',[-1,-1],'fresh')],'x')
    assert a['fit_direction']==b['fit_direction'] and b['groups']['fresh']['positive']==0
    assert a['sign_flip_control']['patterns']==4


def test_cancellation_and_missing_not_forged_direction():
    result=coherence([r('a','a',[1,0]),r('b','b',[-1,0]),r('z','z',[0,0],'fresh'),r('m','m',None,'fresh')],'x')
    assert result['resultant']==0. and result['fit_direction'] is None
    assert result['groups']['fresh']['observed']==1 and result['groups']['fresh']['scored']==0
    assert result['groups']['fresh']['positive']==0 and result['groups']['fresh']['mean_cosine'] is None
    assert result['sign_flip_control']['tail_ge_observed']==4


def test_leave_family_out_excludes_all_forms_and_no_leakage():
    rows=[r('a1','a',[1,0]),r('a2','a',[1,0]),r('b','b',[-1,0]),r('c','c',[-1,0])]
    a=coherence(rows,'x')
    for row in a['rows'][:2]:assert row['cosine']==pytest.approx(-1)
    with pytest.raises(ValueError):coherence(rows+[r('f','a',[1,0],'fresh')],'x')
    with pytest.raises(ValueError):coherence(rows+[r('a1','f',[1,0],'fresh')],'x')


def test_difference_shape_and_missing():
    assert difference(None,np.ones(2)) is None
    assert np.array_equal(difference([2.,1.],[1.,2.]),[1.,-1.])
    with pytest.raises(ValueError):difference([1,2],[1])
    with pytest.raises(ValueError):difference([float('nan')],[1])


def test_svd_distinguishes_axis_energy_from_signed_agreement():
    a=coherence([r('a','a',[1,0]),r('b','b',[-1,0]),r('f','f',[1,0],'fresh')],'x')
    assert a['factor']['top_energy_fraction']==pytest.approx(1.)
    assert a['factor']['oriented_top_axis'] is None # one axis, no consistent sign
    assert a['groups']['fresh']['factor_scored']==0
    b=coherence([r('a','a',[1,0]),r('b','b',[2,0]),r('f','f',[1,0],'fresh')],'x')
    assert b['factor']['oriented_top_axis']==pytest.approx([1.,0.])
    assert b['groups']['fresh']['factor_positive']==1


@pytest.mark.parametrize('bad',[np.array([1+1j]),[True],[1e308],np.zeros(50258)])
def test_bad_direction_geometry_rejected(bad):
    with pytest.raises(ValueError):
        coherence([r('a','a',bad)],'x')
    with pytest.raises(ValueError):
        difference(bad,bad)


def test_over_budget_difference_rejected():
    with pytest.raises(ValueError):
        difference([1e12],[-1e12])

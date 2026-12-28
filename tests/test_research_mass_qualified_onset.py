import pytest
from ziwago.research.mass_qualified_onset import MassQualifiedOnset
def test_low_mass_burst_before_true_onset():
    c=MassQualifiedOnset(.25,3,(1,3))
    x=[.04,.04,.04,0.,0.,.5,.6,.7,.5,.5,.5]
    assert [(i,k) for i,v in enumerate(x) if (k:=c.step(v)) is not None]==[(8,0),(10,1)]
def test_invalid_mass():
    c=MassQualifiedOnset()
    with pytest.raises(ValueError):c.step(float("nan"))

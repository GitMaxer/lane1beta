"""Independent physical conservation controls for the offline comparator only."""
import torch,math,pytest
from tools.probes.nightlab_round03_exact_diffusion import exact_reaction_diffusion, moments, run_native_comparison


@pytest.mark.parametrize('boundary',['reflect','absorbing'])
@pytest.mark.parametrize('n',[1,3,33])
def test_exact_held_source_mass_closure_positivity_and_semigroup(n,boundary):
    g=torch.Generator().manual_seed(7);c=torch.rand(n,dtype=torch.float64,generator=g);q=torch.rand(n,dtype=torch.float64,generator=g)*.1
    saved=(c.clone(),q.clone())
    args=dict(diffusion=.33,tau_ms=50.,boundary=boundary)
    out,ledger=exact_reaction_diffusion(c,q,dt_ms=20.,**args)
    half,r1=exact_reaction_diffusion(c,q,dt_ms=10.,**args)
    stepped,r2=exact_reaction_diffusion(half,q,dt_ms=10.,**args)
    assert float(out.min())>=-1e-13 and abs(ledger['closure_residual'])<1e-10
    torch.testing.assert_close(out,stepped,rtol=1e-12,atol=1e-12)
    for key in ('decay_loss','boundary_loss','held_source'):
        assert ledger[key]==pytest.approx(r1[key]+r2[key],abs=1e-10)
    assert torch.equal(c,saved[0]) and torch.equal(q,saved[1])
    if boundary=='reflect':assert ledger['boundary_loss']==0.
    else:assert ledger['boundary_loss']>0.


def test_d_zero_matches_independent_analytic_held_source():
    c=torch.tensor([.1,2.,5.],dtype=torch.float64);q=torch.tensor([.07,0.,.03],dtype=torch.float64)
    dt=37.;tau=150.
    out,r=exact_reaction_diffusion(c,q,diffusion=0.,tau_ms=tau,dt_ms=dt,boundary='absorbing')
    expected=c*math.exp(-dt/tau)+q*tau*(-math.expm1(-dt/tau))
    torch.testing.assert_close(out,expected,rtol=1e-12,atol=1e-12)
    assert r['boundary_loss']==0 and abs(r['closure_residual'])<1e-10


def test_same_natively_emitted_pulse_has_frozen_native_variance_and_diffusing_reference():
    for r in run_native_comparison():
        assert r['native']['variance']==pytest.approx(r['initial']['variance'],rel=1e-12)
        assert abs(r['native_mass_residual'])<1e-12
        assert abs(r['reflect']['ledger']['closure_residual'])<1e-10
        assert abs(r['absorbing']['ledger']['closure_residual'])<1e-10
        assert r['reflect']['ledger']['minimum']>=-1e-13
        if r['position']==64:
            # Domain is wide enough that wall effects are negligible here.
            assert r['reflect']['moments']['variance']-r['initial']['variance']==pytest.approx(2*.33*r['dt_ms'],rel=1e-5)
        else:
            assert r['absorbing']['ledger']['boundary_loss']>0

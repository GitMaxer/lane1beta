import numpy as np
import pytest
from ziwago.cortex.compatibility_lift import (
    CompatibilityLiftError, solve_compatibility_delta, lift_native_weights,
)


def _projections(n, m, gx, gy):
    p = np.eye(gy)[np.arange(m) % gy]
    r = np.eye(gx)[np.arange(n) % gx].T / (n // gx)
    return r, p


def test_weighted_lift_matches_explicit_pseudoinverse_and_protects_old_response():
    rng = np.random.default_rng(20261225)
    n, m, gx, gy = 32, 32, 4, 4
    mask = rng.random((n,m)) < .55
    edges = np.argwhere(mask)
    count = len(edges)
    cap = np.zeros(mask.shape)
    cap[mask] = rng.uniform(.015,.05,count)
    h = np.ones(mask.shape)
    h[mask] = rng.uniform(.5,5.,count)
    R,P = _projections(n,m,gx,gy)
    A = np.stack([np.outer(R[:,i],P[j]).ravel() for i,j in edges],axis=1)
    X = rng.normal(size=(m,2))
    X /= np.linalg.norm(X,axis=0)
    B = np.zeros((n*2,count))
    for k,(i,j) in enumerate(edges):
        B[i*2:(i+1)*2,k] = X[j]
    raw = rng.normal(size=count)
    feasible = raw - B.T @ np.linalg.pinv(B@B.T) @ (B@raw)
    feasible *= .2*np.min(cap[mask]/np.maximum(np.abs(feasible),1e-20))
    target = (A@feasible).reshape(gx,gy)
    C = np.concatenate((A,B))
    b = np.concatenate((target.ravel(),np.zeros(B.shape[0])))
    expected = np.linalg.lstsq(C/np.sqrt(h[mask]),b,rcond=1e-12)[0]/np.sqrt(h[mask])
    result = solve_compatibility_delta(target,mask,-cap,cap,protected_inputs=X,metric=h,
                                       atol=1e-11,rtol=0,step_tol=1e-12)
    d = result.delta
    np.testing.assert_allclose(d[mask],expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(R@d@P,target,atol=1e-11,rtol=0)
    np.testing.assert_allclose(d@X,0.,atol=1e-11,rtol=0)
    assert np.all(d[~mask] == 0) and np.all(np.abs(d) <= cap)
    assert result.diagnostics['scope'] == 'frozen_linear_external_proposal_only'
    assert result.diagnostics['weighted_cost'] <= .5*np.dot(h[mask]*feasible,feasible)
    plain = solve_compatibility_delta(target,mask,-cap,cap,metric=h)
    assert np.linalg.norm(plain.delta@X) > 1e-4


def test_box_active_solution_not_naive_clipping():
    # Average must be 0.75. With equal metric and first edge cap 0.5,
    # the exact optimum reallocates the remaining update to the second edge.
    mask = np.ones((2,1), dtype=bool)
    hi = np.array([[.5],[1.5]])
    result = solve_compatibility_delta([[.75]],mask,0.,hi)
    np.testing.assert_allclose(result.delta, [[.5],[1.]],atol=1e-9,rtol=0)
    assert result.diagnostics['active_upper'] == 1
    assert result.delta[0,0] == .5


def test_infeasible_bounds_and_protection_fail_closed():
    with pytest.raises(CompatibilityLiftError) as err:
        solve_compatibility_delta([[2.]],np.ones((2,1),bool),-.5,.5)
    assert err.value.diagnostics['status'] == 'INFEASIBLE_COARSE_BOX'
    # Box capacity passes, but complete protected input makes any update impossible.
    with pytest.raises(CompatibilityLiftError) as err:
        solve_compatibility_delta([[.3]],np.ones((2,1),bool),-1.,1.,
                                  protected_inputs=[[1.]], max_iterations=30)
    assert err.value.diagnostics['status'] == 'NOT_CONVERGED'
    assert err.value.diagnostics['max_group_residual'] > .29


def test_effective_release_rectangular_grouping_matches_native_pool_and_protects():
    torch = pytest.importorskip('torch')
    from ziwago.cortex.grouped_external_cortex import _pool_matrix
    # FF: 8 native output rows compressed to 2 groups, 4 input IDs untouched.
    n,m,gx,gy = 8,4,2,4
    R,P = _projections(n,m,gx,gy)
    mask = np.ones((n,m),bool)
    rel = np.array([.5,1.,0.,.75])[None,:] * np.ones((n,1))
    X = np.array([[1.,1.],[1.,1.],[0.,0.],[0.,0.]])  # rank-deficient (repeated column)
    known = np.tile([.1,-.05,0.,.03],(n,1))
    target = R@(known*rel)@P
    result = solve_compatibility_delta(target,mask,-.2,.2,release=rel,protected_inputs=X)
    np.testing.assert_allclose((result.delta*rel)@X,0.,atol=1e-9,rtol=0)
    assert np.all(result.delta[:,2] == 0.)
    pooled = _pool_matrix(torch.from_numpy((result.delta*rel)[None]),gx,gy)[0]
    np.testing.assert_allclose(pooled.numpy(),target,atol=1e-9,rtol=1e-7)


def test_protect_native_instead_of_effective_response():
    mask = np.ones((4,2),bool)
    rel = np.tile([.5,1.],(4,1))
    X = np.ones((2,1))
    target = [[.025]]
    result = solve_compatibility_delta(target,mask,-.5,.5,release=rel,
                                        protected_inputs=X,protect_effective=False)
    np.testing.assert_allclose(result.delta@X,0.,atol=1e-9,rtol=0)
    R,P = _projections(4,2,1,1)
    np.testing.assert_allclose(R@(result.delta*rel)@P,target,atol=1e-9,rtol=1e-7)
    assert np.linalg.norm((result.delta*rel)@X) > .01


def test_zero_cap_and_immutable_mask_and_zero_target():
    mask = np.array([[True,False],[False,True]])
    cap = np.array([[0.,10.],[10.,.2]])
    result = solve_compatibility_delta([[.05]],mask,-cap,cap)
    np.testing.assert_allclose(result.delta,[[0.,0.],[0.,.1]],atol=1e-9,rtol=0)
    assert result.diagnostics['free_edges']==1
    zero = solve_compatibility_delta([[0.]],np.zeros((2,2),bool),-1.,1.)
    assert zero.diagnostics['iterations']==0 and np.all(zero.delta==0.)
    with pytest.raises(CompatibilityLiftError):
        solve_compatibility_delta([[.001]],np.ones((2,2),bool),0.,0.)


def test_materialization_is_validated_and_preserves_bytes_and_anchor():
    base = np.array([[1.,-0.],[0.,1.]],dtype=np.float32)
    frozen = base.tobytes()
    mask = np.array([[True,False],[False,True]])
    result = lift_native_weights(base,[[.125]],mask,-.25,.25,atol=1e-8)
    assert result.weights.dtype == base.dtype and base.tobytes()==frozen
    assert result.weights[~mask].tobytes() == base[~mask].tobytes()
    assert result.diagnostics['max_immutable_delta']==0.
    assert result.diagnostics['materialization_max_delta_error']==0.
    # Delta in float64 is valid but sub-ULP against float32 anchor; reject.
    with pytest.raises(CompatibilityLiftError) as err:
        lift_native_weights(base,[[1e-8]],mask,-.25,.25,atol=1e-12,rtol=0.,step_tol=1e-13)
    assert err.value.diagnostics['status']=='CAST_VIOLATION'
    assert base.tobytes()==frozen


@pytest.mark.parametrize('args,kwargs',[
    (([[0.]],np.ones((2,2)),0.,1.),{}),   # mask not boolean
    (([[0.,0.,0.]],np.ones((2,2),bool),-1.,1.),{}),  # nondivisible
    (([[0.]],np.ones((2,2),bool),.1,1.),{}),  # excludes anchor
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'metric':0.}),
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'release':np.nan}),
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'release':-1.}),
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'protected_inputs':np.ones((3,1))}),
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'protected_inputs':np.ones(2)}),
    (([[0.]],np.ones((2,2),bool),-1.,1.),{'max_iterations':0}),
])
def test_invalid_inputs_rejected(args,kwargs):
    with pytest.raises(ValueError):
        solve_compatibility_delta(*args,**kwargs)


def test_active_bounds_with_old_response_constraints_reallocate_feasibly():
    mask = np.ones((2,2),bool)
    cap = np.array([[.5,.5],[1.5,1.5]])
    result = solve_compatibility_delta([[.75,-.75]],mask,-cap,cap,
                                       protected_inputs=np.ones((2,1)))
    np.testing.assert_allclose(result.delta, [[.5,-.5],[1.,-1.]],atol=1e-8,rtol=0)
    np.testing.assert_allclose(result.delta.sum(1),0.,atol=1e-9,rtol=0)
    assert result.diagnostics['active_upper']==1
    assert result.diagnostics['active_lower']==1

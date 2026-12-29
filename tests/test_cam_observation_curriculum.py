import numpy as np
import pytest
from ziwago.research.cam_observation_curriculum import MODES, exposure_plan


def fixture():
    rng = np.random.default_rng(42)
    return (rng.normal(size=(5, 16)).astype(np.float32),
            rng.normal(size=(4, 5, 16)).astype(np.float32),
            tuple(tuple(map(int, rng.permutation(5))) for _ in range(4)))


def test_budget_energy_and_antithetic():
    c, d, order = fixture()
    before = c.copy(), d.copy()
    for mode in MODES:
        rows = exposure_plan(c, d, order, mode=mode, rms=.2, disposable=True)
        assert tuple(i for i, _ in rows) == sum(order, ())
        assert len(rows) == 20
        e = np.stack([x-c[i] for i, x in rows])
        if mode == "clean_repeat":
            assert not e.any()
        else:
            np.testing.assert_allclose(np.sqrt(np.mean(e**2, axis=1)), .2, atol=1e-7)
        for i in range(len(c)):
            family = np.stack([x-c[j] for j, x in rows if j == i])
            if mode == "noisy_repeat":
                assert np.all(family == family[0])
            elif mode == "antithetic":
                np.testing.assert_allclose(family.sum(0), 0, atol=3e-7)
    np.testing.assert_array_equal(c, before[0])
    np.testing.assert_array_equal(d, before[1])


@pytest.mark.parametrize("bad", ["live", "duplicate", "nan", "wrong_dtype", "zero", "mode", "rms"])
def test_fail_closed(bad):
    c, d, order = fixture()
    opts = dict(mode="independent", rms=.2, disposable=True)
    if bad == "live":
        opts["disposable"] = False
    elif bad == "duplicate":
        order = ((0, 0, 1, 2, 3),) + order[1:]
    elif bad == "nan":
        c[0, 0] = np.nan
    elif bad == "wrong_dtype":
        d = d.astype(np.float64)
    elif bad == "zero":
        d[0, 0] = 0
    elif bad == "mode":
        opts["mode"] = "unknown"
    else:
        opts["rms"] = True
    with pytest.raises(ValueError):
        exposure_plan(c, d, order, **opts)


def test_phase_tangent_distance_energy():
    from tools.probes.cam_observation_phase_geometry_probe import geodesic_directions
    rng=np.random.default_rng(23)
    x=rng.normal(size=32).astype(np.float32)
    a=np.diag(np.geomspace(.1,10,32))
    d=rng.normal(size=(4,32))
    full=geodesic_directions(x,a,d,low=False,antithetic=True)
    low=geodesic_directions(x,a,d,low=True,antithetic=True)
    for v in (full,low):
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.linalg.norm(x),atol=1e-6)
        np.testing.assert_allclose(np.sqrt(np.mean((v-x)**2,axis=1)),.2,atol=1e-7)
        # Pair sums are collinear with the observed center, no tangent drift.
        sums=v[::2].astype(np.float64)+v[1::2].astype(np.float64)
        radial=(sums@x.astype(np.float64))/(x.astype(np.float64)@x.astype(np.float64))
        np.testing.assert_allclose(sums,radial[:,None]*x,atol=4e-7)
    assert np.linalg.norm((low-x)@a.T)<np.linalg.norm((full-x)@a.T)


def test_phase_geometry_rejects_nonfinite():
    from tools.probes.cam_observation_phase_geometry_probe import geodesic_directions
    x=np.ones(8,dtype=np.float32)
    with pytest.raises(ValueError):
        geodesic_directions(x,np.eye(8)*np.nan,np.ones((4,8)),low=True,antithetic=True)

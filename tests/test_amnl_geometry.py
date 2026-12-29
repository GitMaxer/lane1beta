from pathlib import Path

import numpy as np
import pytest

from tools.probes.amnl_flat import BUDGET, bins, schedule
from tools.probes.amnl_geometry import ContactMap, anchors, dual_projection
from tools.probes.amnl_lattice import Lattice, discover
from tools.probes.amnl_panel import corpus


def test_resegmentation_does_not_move_anchors():
    model = Lattice.fit(corpus())
    trial = model.extend([next(c for c in discover(corpus()) if c.raw == b"amber fox")])
    raw = b"amber fox saw Mira!"
    assert model.encode(raw) != trial.encode(raw)
    projection = np.random.default_rng(42).normal(size=(64, 2048))

    def view(m):
        return dual_projection(anchors(m.decode(m.encode(raw))), projection)

    for k, v in view(model).items():
        np.testing.assert_array_equal(v, view(trial)[k])


def test_identity_alone_loses_order():
    projection = np.random.default_rng(71).normal(size=(64, 2048))
    a = dual_projection(anchors(b"Mira saw Mila"), projection)
    b = dual_projection(anchors(b"Mila saw Mira"), projection)
    np.testing.assert_allclose(a["identity"], b["identity"], atol=1.0e-12)
    assert a["dual"] @ b["dual"] < 0.98


def test_vsa_block_and_special_contract():
    units = Lattice.fit(corpus()).units
    codes = [tuple(bins(b"\x01" + u)) for u in units] + [tuple(bins(b"\x00"))]
    assert len(set(codes)) == len(units) + 1
    assert all(
        len(set(c)) == 40 and [i // 256 for i in c] == [k // 5 for k in range(40)]
        for c in codes
    )


def test_matching_budget_and_complete_examples():
    for m in (Lattice(), Lattice.fit(corpus())):
        assert (
            sum(2 + 4 * (len(m.encode(y.encode())) + 1) for _, y in schedule(m))
            == BUDGET
        )


def test_contact_map_uses_real_schema(monkeypatch):
    # Existing integrated lab imports virtual_geometry via its script search path.
    pytest.importorskip("resource")
    pytest.importorskip("sklearn")
    root = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "multidimensional_knowledge"
        / "fabric"
    )
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "integrated"))
    from online_algebra import Schema

    schema = Schema(a=3, v=1)
    m = ContactMap(schema)
    forward = list(m.observe(b"Mira saw Mila"))
    first = schema.matrix(forward)
    reverse = list(m.observe(b"Mila saw Mira"))
    assert forward[0][0] == reverse[-1][0]
    assert forward[1][0] == reverse[1][0] and forward[1] != reverse[1]
    assert all(schema.vector(c).sum() == 3 for c in reverse)
    np.testing.assert_array_equal(first, schema.matrix(forward)[:, : first.shape[1]])
    assert forward == list(m.observe(b"Mira saw Mila"))

"""Run against the five unmodified files from Lane 1 NKB-3 in a separate checkout."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
import numpy as np

from hkb.connectome import Builder
from hkb.coordinates import Axis
from goa.atlas import Interpreter, Term, Question
from goa.native import interpret

REVISION = "8325e886c05e8b71e3806da6f34b66c3790f7a7e"
HASHES = {
    "native_geometric_cognition": "8154158508fd0cc677ec0309d509f205cf4e646080e574bbbe0f4927d8d63beb",
    "native_knowledge_coordinates": "9d786174c8b97adf3182226557b23e0abfdc5da736d8843053f8bef605d1f439",
    "native_knowledge_core": "ffc50b78098bac4bec36b0c4b31872f734acae64e7238c61de94fa5cec8b15dd",
    "native_knowledge_port": "4b5602dd544b60ffa30dc7e12c7f64e6419ecd99a65ad696faa374da41e373e9",
    "native_role_resonance": "e0680e3b92e7b26a3aad73f60a6ff7017ce799285377571078361e772ebeec63",
}


def modules(root):
    # Avoid loading the optional full organism and its GPU dependencies.
    folder = Path(root).resolve()/"ziwago"/"memory"
    for name, pin in HASHES.items():
        data = (folder/(name+".py")).read_bytes().replace(b"\r\n", b"\n").rstrip()+b"\n"
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError(f"wrong pinned NKB source: {name}")
    package = "_lane_nkb3"
    if package in sys.modules:
        raise RuntimeError("run in a fresh process")
    module = types.ModuleType(package)
    module.__path__ = [str(folder)]
    sys.modules[package] = module
    return tuple(importlib.import_module(package+"."+name) for name in list(HASHES)[:3])


class Owner:
    """Only the required topology for the view. No fabricated physical tick."""
    class moe_cortex:
        n_columns = 3


def panel():
    graph = Builder()
    axes = tuple(Axis(name, "v1", "line", "1", role=name)
                 for name in ("object", "relation", "context"))
    ids = []
    for name, values in (("x", (0, 0, 0)), ("a", (0, .3, 1)), ("b", (1, .2, 0))):
        x = graph.register("native", name, "item")
        ids.append(x)
        for k, v in zip(axes, values):
            k.attach(graph, x, (v,), sources=("fixture",))
    return graph.freeze(), ids, axes


def run(root):
    geo, coordinates, core = modules(root)
    rng = np.random.default_rng(905)
    # A data-only test checkpoint with one page per zone. No learning receipt.
    original = core.NativeKnowledgeCore(3)
    checkpoint = original.state()
    for zone, role in enumerate(core.ROLES):
        code = core.HarmonicCode.from_fields(original.layout,
            tuple(rng.normal(size=n) for n in original.layout.roles))
        payload, _ = original.compose(code)
        checkpoint["pages"].append(dict(key=role, zone=zone, revision=0,
            payload=payload.tolist(), protected=False, event="synthetic", sha=core.digest(payload)))
    bank = core.NativeKnowledgeCore.from_state(checkpoint)
    owner = Owner()
    view = coordinates.CoordinateView(owner, bank)
    port = geo.NKB2GeometryPort(owner, bank, view)
    lease = view.compose(*(view.address(r, r) for r in core.ROLES))
    before = bank.fingerprint()
    graph, ids, axes = panel()
    engine = Interpreter()
    rows = []
    for required, energies in ((False, (.95, .6, .35)), (False, (.35, .6, .95)),
                               (True, (.95, .6, .05)), (True, (.95, .6, .95))):
        q = Question("match", "NKB3", tuple(Term(a, 1., required) for a in axes), .6)
        result, choice, pairs = interpret(port, lease, engine, graph, q, ids[0], ids[1:],
                  energy=energies, recurrent=(0.,)*3, chemistry=(.5,)*4, max_zones=3)
        rows.append(dict(energy=energies, required=required,
                         routes=tuple(r.address.role for r in choice.role_plan.routes),
                         pairs=len(pairs), status=result.status,
                         answer=ids.index(result.best) if result.best else None))
    view.reset_context()
    try:
        port.validate(lease)
    except ValueError:
        stale = True
    else:
        stale = False
    view.close()
    if ([r["answer"] for r in rows] != [1, 2, None, 2] or not stale or
            bank.fingerprint() != before or rows[2]["status"] != "unavailable_role"):
        raise RuntimeError(rows)
    return dict(revision=REVISION, owner="synthetic topology", physical_ticks=0,
                unchanged=True, stale_rejected=stale, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkout")
    print(json.dumps(run(p.parse_args().checkout), indent=2))

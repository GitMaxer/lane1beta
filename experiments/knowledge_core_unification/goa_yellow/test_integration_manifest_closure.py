"""Fail closed on missing public API import/callable or undocumented external closure."""
import ast
import importlib
import json
from pathlib import Path

PACKAGE = 'experiments.knowledge_core_unification.goa_yellow'


def test_manifest_import_closure():
    p = Path(__file__).parent
    doc = json.loads((p / 'INTEGRATION_MANIFEST.json').read_text())
    entries = doc['entrypoints']
    assert len(entries) >= 135
    keys = [(r['module'], r.get('function'), r.get('mode')) for r in entries]
    assert len(set(keys)) == len(keys)
    for r in entries:
        name = r['module']
        assert name.isidentifier() and (p / (name + '.py')).is_file()
        fn = r.get('function')
        if 'external_dependency' in r:
            external = r['external_dependency']
            assert r['qualification'].startswith('external_actual_pinned_')
            assert (p / external['source_pins']).is_file()
            assert (p / external['isolated_runner']).is_file()
            # External-only probe is not part of the production import graph.
            # Its independently executed exact source closure is elsewhere.
            if fn:
                tree = ast.parse((p / (name + '.py')).read_text())
                assert any(isinstance(n, ast.FunctionDef) and n.name == fn for n in tree.body)
            continue
        module = importlib.import_module(PACKAGE + '.' + name)
        if fn:
            assert callable(getattr(module, fn, None)), (name, fn)
        if name == 'cognitive_menu':
            mode = r.get('mode', '').split('.')[0]
            if mode.endswith('Intent') and '/' not in mode:
                assert isinstance(getattr(module, mode, None), type), mode

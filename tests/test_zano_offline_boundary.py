"""Promoted reference tools remain explicit, with no active owner import."""
import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "tools.probes.zano_research"


def test_references_import_without_native_owners():
    code = (
        "import sys; "
        "from tools.probes.zano_research import causal_genome, structural_repair, adaptive_horizon; "
        "from tools.probes.zano_research import recurrent_transport, resonant_wiring, interventional_lag, temporal_connectome; "
        "assert 'torch' not in sys.modules; "
        "assert not any(k == 'ziwago' or k.startswith('ziwago.') for k in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=30, check=True)


def test_runtime_and_trainer_have_no_offline_probe_imports():
    for folder in ("ziwago", "training"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith(PACKAGE) for alias in node.names), path
                elif isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith(PACKAGE), path

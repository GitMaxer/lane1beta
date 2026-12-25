"""The active Flat runtime cannot accidentally select the archived laboratory."""
import importlib.util
import subprocess
import sys
from pathlib import Path


def test_active_import_boundary():
    root = Path(__file__).resolve().parents[1]
    legacy_dir = root / "ziwago" / "connectome"
    assert not list(legacy_dir.glob("*.py"))
    spec = importlib.util.find_spec("ziwago.connectome")
    assert spec is None or spec.loader is None  # an empty old directory is harmless
    archived = root / "docs" / "archive" / "connectome"
    assert (archived / "__init__.py").is_file()
    assert (archived / "README.md").is_file()


def test_main_cli_is_flat_guide_not_legacy_trainer():
    p = subprocess.run([sys.executable, "-m", "ziwago", "--help"],
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 0
    assert "active Flat" in p.stdout
    assert "docs.archive.connectome" in p.stdout
    old = subprocess.run([sys.executable, "-m", "ziwago", "pretrain"],
                         capture_output=True, text=True, timeout=30)
    assert old.returncode != 0

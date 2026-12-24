"""pytest conftest: add legacy scripts to sys.path for test imports."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
LEGACY = ROOT / "archive" / "legacy_root"
if LEGACY.exists() and str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

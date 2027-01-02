"""Optional actual external pinned Orange N54 audit, never bundled source."""
import os
import subprocess
import sys
from pathlib import Path
import pytest
HERE=Path(__file__).parent
SOURCE=os.environ.get('GOA_ORANGE_N54_SOURCE')
@pytest.mark.skipif(not SOURCE,reason='requires exact authorized external Orange source')
def test_exact_external_n54_isolated(tmp_path):
    out=tmp_path/'n54.json'
    args=[sys.executable,str(HERE/'run_n54_source_only_isolated.py'),
          '--orange-source',str(Path(SOURCE).resolve()),'--probe-dir',str(HERE.resolve()),'--output',str(out)]
    for p in sys.path:
        if p and Path(p).is_dir() and Path(p).name in ('site-packages','dist-packages','pylibs','stock_runtime_deps'):
            args+=['--dependency-path',str(Path(p).resolve())]
    r=subprocess.run(args,check=True,capture_output=True,text=True,timeout=120)
    assert '3/3 tests, no native/Yellow imports' in r.stdout
    assert out.read_bytes()==(HERE/'N54_SOURCE_ONLY_RESULTS.json').read_bytes()

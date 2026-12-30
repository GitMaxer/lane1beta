"""Run exact archived HMCE2 branch candidates in a disposable Python process.
No writes to live ziwago files, no Flat owner or training. The archived candidate
contains a known stale ContextVar flaw; the companion demonstrates revocable
scope mechanics only. This harness loads explicitly pinned modules in this
process for the focused component tests and must never be imported by runtime.
"""
from hashlib import sha256
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import sys,unittest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
import ziwago.core
PINS={'dendritic_binding':'fc03d5002a287ae6ef4ad6462196a4c5e992ce826ed37e04684e44cc563f72e0','dendrite':'e6ef4f83935fa7cabaa3629ddd0007ec5b71f76922d671191ccd77ee75c1c1b6'}
for part,prefix in PINS.items():
 p=HERE/'native_candidate/ziwago/core'/f'{part}.py';actual=sha256(p.read_bytes()).hexdigest()
 if actual!=prefix:raise RuntimeError('unreviewed archived candidate bytes '+part+' '+actual)
 name='ziwago.core.'+part;s=spec_from_file_location(name,p);m=module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);setattr(ziwago.core,part,m)
loader=unittest.TestLoader();suite=loader.loadTestsFromNames(['test_binding','test_revocable_binding','test_evidence']);result=unittest.TextTestRunner(verbosity=2).run(suite);raise SystemExit(not result.wasSuccessful())

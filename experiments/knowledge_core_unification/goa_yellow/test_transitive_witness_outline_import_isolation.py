"""Fresh CPython process: genuine HKB outline diagnostic never imports native.

Unlike the in-process delta guard, this exercise starts with zero native
modules and asserts zero at exit. Existing whole-suite native imports do not
contaminate this separate evidence.
"""
import os,subprocess,sys
from pathlib import Path
import pytest

HERE=Path(__file__).absolute().parent
CORE=os.environ.get('GOA_HKB_ULTIMATE_CORE')

@pytest.mark.skipif(not CORE,reason='requires actual pinned HKB core')
def test_outline_fresh_subprocess_zero_native_imports():
    # Package-root execution, not local top-level goa_yellow aliases. An
    # explicit child -I prevents PYTHONPATH/current-directory substitution.
    from experiments.knowledge_core_unification.goa_yellow import test_transitive_witness_outline as original
    root=Path(original.__file__).absolute().parents[3]
    assert (root/'experiments'/'knowledge_core_unification'/'goa_yellow'/'test_transitive_witness_outline.py').is_file()
    code=r'''
import sys,unittest,os
root,core=sys.argv[1:3]
sys.path.insert(0,root)
# Optional already configured dependency paths belong to the same parent
# interpreter; root takes precedence, no package-local alias path.
for p in sys.argv[3:]:
    if p not in sys.path:sys.path.append(p)
os.environ['GOA_HKB_ULTIMATE_CORE']=core
def native():return set(n for n in sys.modules if n.startswith(('ziwago','torch')))
assert native()==set(),native()
from experiments.knowledge_core_unification.goa_yellow import test_transitive_witness_outline as t
assert native()==set(),native()
s=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(t.TestOutline))
assert s.wasSuccessful() and not s.skipped and s.testsRun==5,(s.testsRun,s.skipped,s.errors,s.failures)
assert native()==set(),native()
print('actual outline fresh tests=5 native_modules_before=0 after=0')
'''
    # Some authorized source-only dependency installations are external to
    # site-packages. Preserve only actual dependency paths, not package-local
    # directories (qualified root above must remain the only project root).
    # Exact already imported pytest distribution origin also covers an
    # explicitly configured nonstandard CPU/dependency installation.
    deps=[str(Path(pytest.__file__).absolute().parent.parent)]
    for p in sys.path:
        if p and Path(p).is_dir() and Path(p).name in ('site-packages','dist-packages','pylibs'):
            if p not in deps:deps.append(p)
    env=os.environ.copy()
    env.pop('GOA_TRANSITIVE_OUTLINE_RESULTS',None)
    r=subprocess.run([sys.executable,'-I','-B','-c',code,str(root),str(Path(CORE).absolute()),*deps],
                     cwd=root,env=env,capture_output=True,text=True,timeout=120)
    assert r.returncode==0,(r.stdout,r.stderr)
    assert 'actual outline fresh tests=5 native_modules_before=0 after=0' in r.stdout

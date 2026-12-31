"""Run Orange detached/base components without optional native candidate.
Three explicit native candidate test modules are NOT run by this command;
run full discovery in materialized UNQUALIFIED copy for them. This is not a
replacement for the repository's existing reviewed Wave42/CI gates.
"""
from pathlib import Path
import unittest
from .materialize_native_candidate import runtime_digest,REVIEWED

NATIVE_ONLY=('test_native_source_afferent','test_phase_source_afferent','test_physical_branch_chart')

def main():
    root=Path(__file__).resolve().parents[3];here=Path(__file__).resolve().parent
    if runtime_digest(root)!=REVIEWED:raise ValueError('reviewed base only; use full discovery in candidate copy')
    print('Explicit native-only exclusions (run full suite in isolated candidate copy):',', '.join(NATIVE_ONLY),flush=True)
    prefix=__package__;modules=[prefix+'.'+f.stem for f in sorted(here.glob('test_*.py')) if f.stem not in NATIVE_ONLY]
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(modules));raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()

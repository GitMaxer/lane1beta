"""Actual non-synthetic post-review regressions; run from repository root."""
import pathlib,subprocess,sys,os
root=pathlib.Path(__file__).parent
checks={
 'empty_scope':("actual source commit source_and_memory_current","scope update success [('scope-0', 0, True), ('scope-1', 1, True)]"),
 'guard_race':('baseline hypothesis True','changed guard proof refused','fresh issue stale_or_unqualified_feature_law'),
 'guard_short':('raw direct constructor guard current False 1','admission refused'),
 'mask_alias':('mutable mask refused',),
 'spec_alias':('mutable model refused',),
 'guard_collision':('actual collision duplicate_conflict','enrolled refused independent guard cell quarantined'),
 'legacy_guard':('baseline hypothesis True True','fresh route after guard withdrawal refused False False'),
}
for name,expected in checks.items():
    p=subprocess.run([sys.executable,'-B',str(root/f'repro_{name}.py')],capture_output=True,text=True,env={**os.environ,'PYTHONPATH':os.getcwd(),'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
    if p.returncode or not all(x in p.stdout for x in expected):raise RuntimeError(f'{name}: {p.returncode}\n{p.stdout}\n{p.stderr}')
    print(f'{name}: PASS')
print(f'{len(checks)}/{len(checks)} actual focused cross-review regressions')

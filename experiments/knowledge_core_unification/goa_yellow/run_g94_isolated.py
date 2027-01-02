"""Portable exact-source G94 independent diagnostic runner.

No repository imports/edits, no PYTHONPATH reliance, no stock runtime. Copies
only the 64 pinned Orange source blobs and four pinned Yellow consumer modules
into one temporary namespace-root. Copies exact test/probe to separate runner
folder. Actual U16 reference remains an independently pinned external file
tree with adjacent examples/chess.json. Uses isolated Python subprocess.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
PREFIX=Path('experiments/knowledge_core_unification/goa_yellow')
ORANGE_MANIFEST_SHA='680c9680af8ca433e8d4fa3901b19df0409536bc18229d10bc9be9ebbd3cfeef'
PROBE_SHA='6b6b5f5cf3d728c9af5dc1dbb844ef284773ca3e2e9623da39eb71bc5460ba40'
TEST_SHA='3522908b248f041d60923924f478a8db28faffa85af4ef96b718031da7aa034a'
YELLOW_BLOBS={'__init__.py':'de0c408a3ae69ebbf52b245118f1781fd49ad448',
              'goa_native.py':'b33ee9c07f1ca328d7d3b84d53c6af18f6e612ea',
              'extraction.py':'18025439502fefb821ee33a89f0dd6c95a90270f',
              'hkb_direct.py':'465007dc6298b2bb7b8c7f18e006415711bde53a'}
CORE_SHA='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
CHESS_SHA='43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc'
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def copy_exact(src,dst,*,sha256=None,git_blob=None):
    raw=Path(src).read_bytes()
    require(sha256 is None or sha(raw)==sha256,f'source SHA mismatch: {src}')
    require(git_blob is None or blob(raw)==git_blob,f'source blob mismatch: {src}')
    dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)

CHILD=r'''
import os,sys,runpy,unittest,importlib,json
from pathlib import Path
root,runner,u16,output,*deps=sys.argv[1:]
assert sys.flags.isolated==1
sys.path[:0]=[root,runner,*deps]
sys.dont_write_bytecode=True
os.environ['GOA_ORANGE_G94_SOURCE']=root
os.environ['GOA_HKB_CORE_PATH']=str(Path(u16)/'hkb/core.py')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
# Original author functions have no pytest fixture dependencies for invocation;
# importing their fixture requires pytest available. No filesystem discovery
# because importlib canonical package names only. This avoids namespace package
# direct pytest path collection accidentally loading repo-local hkb.__init__.
from experiments.knowledge_core_unification.goa_orange_integration import test_geometry_advisory as author
import experiments.knowledge_core_unification.hkb as orange_hkb
assert Path(orange_hkb.__file__).resolve().is_relative_to(Path(root).resolve())
author_checks=[]
for name in ('test_advisory_four_plans_current_roles_and_no_native_authority','test_advisory_preflight_refusal_never_native'):
    getattr(author,name)();author_checks.append(name)
print('Original author G94 tests: 2/2 passed',flush=True)
t=importlib.import_module('test_g94_detached_probe')
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(t.G94))
ok=result.wasSuccessful() and len(result.skipped)==0 and result.testsRun==6
obj=dict(tests_run=result.testsRun,success=ok,rows=t.ROWS)
if output:
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
assert not any(n.startswith(('ziwago','torch')) for n in sys.modules)
print('Isolated exact source tests:',result.testsRun,'success:',ok,'skipped:',len(result.skipped),flush=True)
raise SystemExit(0 if ok else 1)
'''
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orange-source',type=Path,required=True,help='external source root containing experiments/knowledge_core_unification/... 64 pinned files')
    p.add_argument('--u16-reference',type=Path,required=True,help='external U16 reference root containing hkb/core.py and examples/chess.json')
    p.add_argument('--yellow-source',type=Path,required=True,help='GOA-Yellow repository root or exact goa_yellow package directory')
    p.add_argument('--probe-dir',type=Path,default=Path(__file__).parent,help='directory containing exact probe, test and source manifest')
    p.add_argument('--dependency-path',type=Path,action='append',default=[],help='optional installed dependency path (e.g. pytest, numpy, scipy) only')
    p.add_argument('--output',type=Path,help='optional compact independent receipt JSON')
    a=p.parse_args()
    o=a.orange_source.resolve();u=a.u16_reference.resolve();y=a.yellow_source.resolve();f=a.probe_dir.resolve()
    y=y/PREFIX if (y/PREFIX).is_dir() else y
    for name,pin in [('hkb/core.py',CORE_SHA),('examples/chess.json',CHESS_SHA)]:
        path=u/name;require(path.is_file() and sha(path.read_bytes())==pin,f'actual U16 file missing or pin mismatch: {path}')
    manifest=f/'ORANGE_G94_SOURCE_PINS.json';raw=manifest.read_bytes()
    require(sha(raw)==ORANGE_MANIFEST_SHA,'exact Orange source manifest required')
    spec=json.loads(raw);require(spec['remote_commit']=='8c3e978aebfd0252b4060bdb3e70a3cb062a76c7' and len(spec['files'])==64,'unexpected source inventory')
    with tempfile.TemporaryDirectory(prefix='goa-g94-isolated-') as tmp:
        base=Path(tmp);root=base/'source';runner=base/'runner';runner.mkdir()
        for row in spec['files']:
            rel=Path(row['path']);require(not rel.is_absolute() and '..' not in rel.parts,'unsafe source path')
            copy_exact(o/rel,root/rel,sha256=row['sha256'],git_blob=row['blob'])
        for name,pin in YELLOW_BLOBS.items():copy_exact(y/name,root/PREFIX/name,git_blob=pin)
        copy_exact(manifest,runner/manifest.name,sha256=ORANGE_MANIFEST_SHA)
        copy_exact(f/'g94_detached_probe.py',runner/'g94_detached_probe.py',sha256=PROBE_SHA)
        copy_exact(f/'test_g94_detached_probe.py',runner/'test_g94_detached_probe.py',sha256=TEST_SHA)
        child=base/'child.py';child.write_text(CHILD)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        # Prevent arbitrary ambient Python import paths in the child.
        env.pop('PYTHONPATH',None)
        args=[sys.executable,'-I',str(child),str(root),str(runner),str(u),
              str(a.output.resolve()) if a.output else '',*(str(p.resolve()) for p in a.dependency_path)]
        return subprocess.run(args,cwd=base,env=env,check=False).returncode
if __name__=='__main__':raise SystemExit(main())

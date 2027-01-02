"""Portable exact Orange G105 source-only replay, separate from G94 runner.
Only 73 pinned external source blobs copied into temporary namespace root.
No GOA-Yellow import, native runtime, HKB-U16/physical or repository writes.
"""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
MANIFEST_SHA='2b177b6b2113897c187158326a61ca1bd4db0133696cb2d0cbd892d9616f1f52'
TEST_SHA='2db309774c06bd4b05ec477490645fe8452ad87a9e1a200f5781742bf3681de6'
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def copy_exact(src,dst,*,sha256,git_blob=None):
    raw=Path(src).read_bytes();require(sha(raw)==sha256 and (git_blob is None or blob(raw)==git_blob),f'source pin mismatch: {src}')
    dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
CHILD=r'''
import os,sys,runpy
from pathlib import Path
root,runner,out,*deps=sys.argv[1:]
assert sys.flags.isolated==1
sys.path[:0]=[root,*deps]
sys.dont_write_bytecode=True
os.environ['GOA_ORANGE_G105_SOURCE']=root
os.environ['GOA_G105_AUDIT_OUTPUT']=out
from experiments.knowledge_core_unification.goa_orange_integration import test_contrastive_geometry_advisory as author
import experiments.knowledge_core_unification.hkb as orange_hkb
assert Path(orange_hkb.__file__).resolve().is_relative_to(Path(root).resolve())
names=('test_advisory_current_residual_source_proofs_dedup','test_advisory_raw_current_proof_and_stale_refusal','test_calibrated_query_group_is_bound_not_substitutable')
for name in names:getattr(author,name)()
print('Original G105 3/3 passed',flush=True)
runpy.run_path(str(Path(runner)/'test_g105_current_scope.py'),run_name='__main__')
'''
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orange-source',type=Path,required=True)
    p.add_argument('--probe-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--dependency-path',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.orange_source.resolve();probe=a.probe_dir.resolve()
    manifest=probe/'ORANGE_G105_SOURCE_PINS.json';raw=manifest.read_bytes()
    require(sha(raw)==MANIFEST_SHA,'exact G105 manifest required')
    spec=json.loads(raw)
    require(spec['remote_commit']=='252d54e99f3b1a558462b78fe946da5631ee5dca' and len(spec['files'])==73,'unexpected source inventory')
    with tempfile.TemporaryDirectory(prefix='goa-g105-isolated-') as tmp:
        base=Path(tmp);root=base/'source';runner=base/'runner';runner.mkdir()
        for row in spec['files']:
            rel=Path(row['path']);require(not rel.is_absolute() and '..' not in rel.parts,'unsafe source path')
            copy_exact(source/rel,root/rel,sha256=row['sha256'],git_blob=row['blob'])
        copy_exact(manifest,runner/manifest.name,sha256=MANIFEST_SHA)
        copy_exact(probe/'test_g105_current_scope.py',runner/'test_g105_current_scope.py',sha256=TEST_SHA)
        child=base/'child.py';child.write_text(CHILD)
        out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('PYTHONPATH',None)
        args=[sys.executable,'-I',str(child),str(root),str(runner),str(out),*(str(p.resolve()) for p in a.dependency_path)]
        return subprocess.run(args,cwd=base,env=env,check=False).returncode
if __name__=='__main__':raise SystemExit(main())

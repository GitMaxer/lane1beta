"""Portable exact Orange N54-style independent source-only replay.

Uses prior 73-file exact closure only because the recorded full latest
GitHub compare has zero overlap and eight directly reread latest blobs agree.
No external source vendored, no Yellow/native source or provider import.
"""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
PIN='744a183271a29836177fab242674b04d04e738a83001f2175c19ce17ab58d7e7'
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
CHILD=r'''
import json,os,runpy,sys
from pathlib import Path
root,manifest,test,out,*deps=sys.argv[1:]
assert sys.flags.isolated==1
sys.path[:0]=[root,*deps]
os.environ['GOA_N54_AUDIT_OUTPUT']=out
allowed={str((Path(root)/v['path']).resolve()) for v in json.loads(Path(manifest).read_bytes())['files']}
assert not any(n.startswith(('ziwago','torch','experiments.knowledge_core_unification.goa_yellow'))for n in sys.modules)
status=0
try:runpy.run_path(test,run_name='__main__')
except SystemExit as exc:status=exc.code
assert status==0,status
assert not any(n.startswith(('ziwago','torch','experiments.knowledge_core_unification.goa_yellow'))for n in sys.modules)
for n,m in tuple(sys.modules.items()):
    if n.startswith(('experiments.knowledge_core_unification.goa_orange','experiments.knowledge_core_unification.hkb','experiments.knowledge_core_unification.hmce','experiments.knowledge_core_unification.microfield','experiments.hmce.typed_atlas')):
        f=getattr(m,'__file__',None)
        if f:assert str(Path(f).resolve()) in allowed,(n,f)
print('actual latest unchanged Orange source closure, 3/3 tests, no native/Yellow imports')
'''
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orange-source',type=Path,required=True)
    p.add_argument('--probe-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--dependency-path',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.orange_source.resolve();probe=a.probe_dir.resolve()
    raw=(probe/'N54_SOURCE_ONLY_PINS.json').read_bytes();require(sha(raw)==PIN,'exact N54 pin manifest')
    spec=json.loads(raw)
    mpath=probe/'ORANGE_G105_SOURCE_PINS.json';mraw=mpath.read_bytes()
    require(sha(mraw)==spec['previous_closure_manifest_sha256'],'prior exact closure manifest')
    manifest=json.loads(mraw);require(manifest['remote_commit']==spec['previous_closure_commit'] and len(manifest['files'])==73,'prior closure pin')
    draw=(probe/'UPSTREAM_ORANGE_C0_DELTA.json').read_bytes()
    require(sha(draw)==spec['full_compare_manifest_sha256'],'exact latest compare archive')
    d=json.loads(draw)
    require((d['base'],d['head'],d['status'],d['ahead_by'],d['behind_by'],len(d['files']))==
            (spec['previous_closure_commit'],spec['remote_commit'],'ahead',67,0,202),'latest compare scope')
    files={x['path']:x for x in manifest['files']}
    require(not set(files)&{x['path'] for x in d['files']},'unexpected closure source change')
    require(all(files[p]['blob']==b for p,b in spec['direct_latest_blob_reads'].items()),'latest direct blob mismatch')
    test=probe/'n54_source_only_replay.py'
    require(sha(test.read_bytes())==spec['independent_test_sha256'],'exact independent test')
    with tempfile.TemporaryDirectory(prefix='orange-n54-source-')as tmp:
        root=Path(tmp)
        for rel,row in files.items():
            src=source/rel;dst=root/rel
            require(src.resolve().is_relative_to(source) and dst.resolve().is_relative_to(root),'path boundary')
            b=src.read_bytes();require(sha(b)==row['sha256'] and blob(b)==row['blob'] and len(b)==row['bytes'],f'exact source mismatch: {rel}')
            dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
        cmd=[sys.executable,'-I','-B','-c',CHILD,str(root),str(mpath),str(test),str(a.output.resolve()),*map(str,a.dependency_path)]
        r=subprocess.run(cmd,cwd=root,check=True)
if __name__=='__main__':main()

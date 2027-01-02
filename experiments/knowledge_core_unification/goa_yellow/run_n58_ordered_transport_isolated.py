"""Reproduce the exact N58 ordered transport source-only audit.

Supply separately obtained authorized exact external Orange, GOA-Yellow
and U16 sources. Copies only 55 admitted Python files + 2 U16 files into
an isolated temporary namespace; no repo writes, native or provider call.
"""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
PIN='980677c2d8126ee53c29e791953b304286204442a03f8ee90983bafc02bae3cb'
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def checked_file(root,row):
    p=root/row['path'];require(p.resolve().is_relative_to(root),'path boundary')
    require(p.stat().st_size==row['bytes'],'exact file length '+row['path'])
    b=p.read_bytes()
    require((sha(b),blob(b),len(b))==(row['sha256'],row['blob'],row['bytes']),'exact file mismatch '+row['path'])
    return b
def copy(dest,row,b):
    p=dest/row['path'];require(p.resolve().is_relative_to(dest),'destination boundary')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
CHILD=r'''
import json,os,runpy,sys
from pathlib import Path
root,u16,manifest,test,out,*deps=sys.argv[1:]
assert sys.flags.isolated==1
sys.path[:0]=[root,*deps]
os.environ.update(GOA_N58_U16_REFERENCE=u16,GOA_N58_COMBINED_ROOT=root,GOA_N58_ORDERED_REPLAY_OUTPUT=out)
allowed={str((Path(root)/v['path']).resolve()) for v in json.loads(Path(manifest).read_bytes())['files']}
assert not any(n.startswith(('ziwago','torch'))for n in sys.modules)
status=0
try:runpy.run_path(test,run_name='__main__')
except SystemExit as exc:status=exc.code
assert status==0,status
assert not any(n.startswith(('ziwago','torch'))for n in sys.modules)
for n,m in tuple(sys.modules.items()):
    if n.startswith(('experiments.knowledge_core_unification.','experiments.hmce.')):
        f=getattr(m,'__file__',None)
        if f:assert str(Path(f).resolve()) in allowed,(n,f)
result=json.loads(Path(out).read_bytes())
assert result['tests_run']==3 and result['success'] and not result['skips']
assert set(result['loaded_source_paths'])=={str(Path(f).relative_to(root))for f in allowed}
print('exact external 39 + Yellow16 + U16 two-file source closure; 3/3 tests, no native imports')
'''
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orange-source',type=Path,required=True)
    p.add_argument('--yellow-source',type=Path,required=True)
    p.add_argument('--u16-reference',type=Path,required=True)
    p.add_argument('--probe-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--dependency-path',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();probe=a.probe_dir.resolve();out=a.output.resolve()
    manifest=probe/'N58_ORDERED_TRANSPORT_SOURCE_PINS.json'
    raw=manifest.read_bytes();require(sha(raw)==PIN,'exact source pins')
    spec=json.loads(raw)
    require(len(spec['files'])==55 and len({x['path']for x in spec['files']})==55,'explicit source inventory')
    require(len(spec['u16'])==2,'exact U16 two-file inventory')
    test=probe/spec['test']['path'];checked_file(probe,spec['test'])
    sources={'orange':a.orange_source.resolve(),'yellow':a.yellow_source.resolve()}
    with tempfile.TemporaryDirectory(prefix='n58-two-author-sources-')as tmp:
        tmp=Path(tmp);root=tmp/'combined';u16=tmp/'u16';root.mkdir();u16.mkdir()
        for row in spec['files']:copy(root,row,checked_file(sources[row['origin']],row))
        for row in spec['u16']:copy(u16,row,checked_file(a.u16_reference.resolve(),row))
        cmd=[sys.executable,'-I','-B','-c',CHILD,str(root),str(u16),str(manifest),str(test),str(out),
             *[str(x.resolve())for x in a.dependency_path]]
        subprocess.run(cmd,cwd=root,check=True)
        require(sha(out.read_bytes())==spec['expected_result_sha256'],'exact frozen independent outcome mismatch')
if __name__=='__main__':main()

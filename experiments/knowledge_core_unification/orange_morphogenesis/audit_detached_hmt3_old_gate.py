"""M446 check the existing approved Wave42 record on the exact OLD runtime.
Review-only separate layout from M444; no pin edits, no replacement gate,
no assertion of current HMT3 source qualification and never modify CI.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tarfile
from .materialize_native_candidate import runtime_digest,REVIEWED
from .materialize_detached_hmt3 import SHARED

def audit(root,dest,deps):
    root=Path(root).resolve(strict=True);dest=Path(dest).resolve(strict=True);deps=Path(deps).resolve(strict=True)
    if root==dest or root in dest.parents or dest in root.parents or runtime_digest(dest)!=REVIEWED:raise ValueError('only exact prior approved isolated runtime')
    marker=json.loads((dest/'layout_receipt.json').read_text())
    if marker.get('shared')!=SHARED or marker.get('production_qualified')is not False:raise ValueError('explicit review-only layout required')
    if not (dest/'tools/probes').exists():
        with subprocess.Popen(['git','archive',SHARED,'tools/probes'],cwd=root,stdout=subprocess.PIPE)as p:
            with tarfile.open(fileobj=p.stdout,mode='r|*')as t:t.extractall(dest,filter='data')
            if p.wait():raise RuntimeError('exact source archive failed')
    entries=subprocess.check_output(['git','ls-tree','-r','-z',SHARED,'tools/probes'],cwd=root).split(b'\0');count=0
    for z in entries:
        if not z:continue
        meta,name=z.split(b'\t',1);mode,kind,pin=meta.split();p=dest/os.fsdecode(name)
        if kind!=b'blob'or mode not in(b'100644',b'100755')or p.is_symlink()or not p.is_file():raise ValueError('nonregular old qualification source')
        b=p.read_bytes();sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest().encode()
        if sha!=pin:raise ValueError('modified old qualification input')
        count+=1
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(dest,deps))),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.run([sys.executable,'-m','tools.probes.prepare_wave42_criticality_source_qualification','--record','wave42-criticality-b0481df'],cwd=dest,env=env,text=True,capture_output=True,timeout=120)
    q=subprocess.run([sys.executable,'-c','import tools.probes.zano_research_criticality_b0481df as r; print(r.__name__)'],cwd=dest,env=env,text=True,capture_output=True,timeout=120)if p.returncode==0 else None
    assert runtime_digest(dest)==REVIEWED
    return dict(scope='existing approved record only on separate exact old 233-file source; HMT3 modules detached explicit experiment',shared=SHARED,exact_original_probe_files=count,old_runtime=list(REVIEWED),old_record_prepare_ok=p.returncode==0,old_consumer_import_ok=q is not None and q.returncode==0,old_prepare_log=p.stdout+p.stderr,old_import_log=(q.stdout+q.stderr)if q else None,current_hmt3_runtime_qualified=False,ci_changed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--detached',type=Path,required=True);p.add_argument('--deps',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(Path(__file__).resolve().parents[3],a.detached,a.deps);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(r);raise SystemExit(not(r['old_record_prepare_ok']and r['old_consumer_import_ok']))

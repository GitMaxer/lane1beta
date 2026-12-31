"""M414: isolated layout comparator of HMT1+2, not a qualification bypass.
Both original HMT module bytes are kept together outside the reviewed native
package; the old native SDR file is restored exactly only in the fresh copy.
No runtime method injection, no gate/pin edits, no changes to repository.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, tempfile
from pathlib import Path
from .materialize_native_candidate import runtime_digest,REVIEWED
from .materialize_detached_hmt import BASE,OLD_SDR_SHA,NEW_SDR_SHA,HMT_SHA
SHARED='0f57302a9748a0b22c1fe43751835779d49b0dc5'
CURRENT=('c1e83049bd8bb8ff829faabb6f62a18740c5a48074648e86148f0d41c6f72f37',235)
MODULES={'harmonic_microzones.py':HMT_SHA,'adaptive_harmonic_morphogenesis.py':'34b93d47fc6581d94be4d36769cb6cee4831fe0a3cd147981dd920b91e78b326'}

def sha(x):return hashlib.sha256(x).hexdigest()
def once(text,before,after):
    if text.count(before)!=1:raise ValueError('unexpected test layout; review first')
    return text.replace(before,after)

def prepare(root,dest):
    root=Path(root).resolve(strict=True);rawdest=Path(dest)
    if rawdest.exists() or rawdest.is_symlink():raise ValueError('fresh explicit directory required')
    dest=rawdest.resolve()
    if not dest.parent.is_dir() or root in dest.parents or dest in root.parents:raise ValueError('directory must be outside repository')
    if runtime_digest(root)!=CURRENT:raise ValueError('exact HMT2 current source required')
    old=subprocess.check_output(['git','show',BASE+':ziwago/core/sdr.py'],cwd=root)
    if sha(old)!=OLD_SDR_SHA or sha((root/'ziwago/core/sdr.py').read_bytes())!=NEW_SDR_SHA:raise ValueError('SDR source mismatch')
    modules={}
    for name,pin in MODULES.items():
        p=root/'ziwago/core'/name
        if p.is_symlink() or not p.is_file():raise ValueError('invalid native module')
        modules[name]=p.read_bytes()
        if sha(modules[name])!=pin:raise ValueError('HMT source mismatch')
    tests={}
    for name in ('test_harmonic_microzones.py','test_adaptive_harmonic_morphogenesis.py'):
        text=(root/'tests'/name).read_text()
        text=once(text,'from ziwago.core import harmonic_microzones as h','from detached_hmt2 import harmonic_microzones as h')
        if name.startswith('test_harmonic_'):text=once(text,'table = enc.compile_harmonic_microzones(ids)','table = h.compile_native_tokens(enc, ids)')
        else:text=once(text,'from ziwago.core import adaptive_harmonic_morphogenesis as a','from detached_hmt2 import adaptive_harmonic_morphogenesis as a')
        tests[name]=text
    with tempfile.TemporaryDirectory(prefix='.hmt2-review-',dir=dest.parent) as tmp:
        stage=Path(tmp)/'copy';stage.mkdir();shutil.copytree(root/'ziwago',stage/'ziwago',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        pkg=stage/'detached_hmt2';pkg.mkdir();(pkg/'__init__.py').write_text('"""Detached review comparator; not a native default."""\n')
        for name,raw in modules.items():
            (pkg/name).write_bytes(raw);(stage/'ziwago/core'/name).unlink()
        (stage/'ziwago/core/sdr.py').write_bytes(old)
        (stage/'tests').mkdir()
        for name,text in tests.items():(stage/'tests'/name).write_text(text)
        assert runtime_digest(stage)==REVIEWED and runtime_digest(root)==CURRENT
        receipt=dict(scope='isolated source-layout comparator only; exact previously reviewed runtime bytes; no claim of current HMT2 native or consumer admission',shared_sha=SHARED,base_sha=BASE,current_runtime=list(CURRENT),detached_runtime=list(REVIEWED),detached_modules=MODULES,production_qualified=False,wave42_consumer_qualified=False,modified_repository=False)
        (stage/'layout_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        if dest.exists() or dest.is_symlink():raise ValueError('destination changed')
        stage.rename(dest)
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);args=p.parse_args();print(json.dumps(prepare(Path(__file__).resolve().parents[3],args.dest),indent=2,sort_keys=True))

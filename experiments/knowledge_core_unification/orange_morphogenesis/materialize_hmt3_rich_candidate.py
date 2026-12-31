"""M431 disposable UNQUALIFIED HMT3+rich physical receiver comparator.
No gate, reviewed namespace, production default or repository native source
is changed. Exact shared HMT3 source and pre-existing experimental sidecar
payload only. The resulting package is a new unreviewed research runtime.
"""
from pathlib import Path
import argparse,json,shutil,tempfile,hashlib
from .materialize_native_candidate import runtime_digest,PAYLOADS,REL
SOURCE=('abc047160cde5e8359cbe133b9ccefdf2c22734dc95d3bbfc942066aa66366ef',237)

def prepare(root,dest):
    root=Path(root).resolve(strict=True);raw=Path(dest)
    if raw.exists()or raw.is_symlink():raise ValueError('fresh candidate required')
    target=raw.resolve()
    if not target.parent.is_dir()or root in target.parents or target in root.parents or runtime_digest(root)!=SOURCE:raise ValueError('exact HMT3 source and isolated destination')
    payload={}
    for name,pin in PAYLOADS.items():
        p=root/REL/name;raw=p.read_bytes()
        if p.is_symlink()or hashlib.sha256(raw).hexdigest()!=pin:raise ValueError('unreviewed candidate payload mismatch')
        payload[name]=raw
    with tempfile.TemporaryDirectory(prefix='.hmt3-rich-',dir=target.parent)as tmp:
        stage=Path(tmp)/'copy';stage.mkdir();shutil.copytree(root/'ziwago',stage/'ziwago',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        if runtime_digest(stage)!=SOURCE:raise ValueError('source copy mismatch')
        for k,v in payload.items():
            dst=stage/'ziwago/cortex'/k
            if dst.exists():raise ValueError('payload already present')
            dst.write_bytes(v)
        candidate=runtime_digest(stage);assert candidate[1]==SOURCE[1]+len(payload)
        receipt=dict(scope='isolated unqualified rich HMT3 candidate, no qualification records changed',source=list(SOURCE),candidate=list(candidate),payload=PAYLOADS,production_qualified=False,wave42_qualified=False)
        (stage/'UNQUALIFIED_HMT3_RICH.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        if target.exists()or runtime_digest(root)!=SOURCE:raise ValueError('source changed')
        stage.rename(target)
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(Path(__file__).resolve().parents[3],a.dest),indent=2,sort_keys=True))

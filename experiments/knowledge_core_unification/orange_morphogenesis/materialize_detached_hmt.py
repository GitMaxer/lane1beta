"""M409 review-only alternate HMT placement, outside repository.
Keep exact previously reviewed runtime bytes in a fresh disposable copy;
move HMT module into a detached research namespace and invoke its explicit
capture function (no sdr method injection). Does not change branch, CI,
reviewed manifest, or source qualification. Not an approval of Wave42
consumer bytes or of any native runtime default.
"""
import argparse,json,hashlib,shutil,subprocess
from pathlib import Path
from .materialize_native_candidate import runtime_digest,REVIEWED
SHARED='33382acde4fa939c14cbcc735f21fd9a70aabfa2'
BASE='14e178835ac089624a72da50562501dbbfc0e0ff'
HMT_RUNTIME=('1af193504021af222da6c708656bd3b350f01c4f8ececee35cb5395d0a2d7e28',234)
HMT_SHA='d716b858ffec2a524b8e5892ceb4373d62db949667a0fb1d6947a3819af0c6be'
OLD_SDR_SHA='d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b'
NEW_SDR_SHA='b9905bebcd43d1445b6aa1a90762c5afd8ccd51d90e28e98c456cd395273f09c'
def sha(x):return hashlib.sha256(x).hexdigest()
def prepare(root,dest):
    root=Path(root).resolve(strict=True);dest=Path(dest).resolve()
    if dest.exists()or not dest.parent.is_dir()or root in dest.parents or dest in root.parents:raise ValueError('fresh explicit detached directory outside repository')
    if runtime_digest(root)!=HMT_RUNTIME:raise ValueError('exact HMT shared source runtime required')
    source=root/'ziwago/core/harmonic_microzones.py';old=subprocess.check_output(['git','show',BASE+':ziwago/core/sdr.py'],cwd=root)
    if sha(source.read_bytes())!=HMT_SHA or sha(old)!=OLD_SDR_SHA or sha((root/'ziwago/core/sdr.py').read_bytes())!=NEW_SDR_SHA:raise ValueError('pinned source bytes mismatch')
    test=(root/'tests/test_harmonic_microzones.py').read_text()
    before='from ziwago.core import harmonic_microzones as h';after='import detached_hmt as h';call='table = enc.compile_harmonic_microzones(ids)'
    if test.count(before)!=1 or test.count(call)!=1:raise ValueError('known detached test adaptation required')
    dest.mkdir();shutil.copytree(root/'ziwago',dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));(dest/'detached_hmt.py').write_bytes(source.read_bytes());(dest/'ziwago/core/sdr.py').write_bytes(old);(dest/'ziwago/core/harmonic_microzones.py').unlink()
    (dest/'tests').mkdir();(dest/'tests/test_detached_hmt.py').write_text(test.replace(before,after).replace(call,'table = h.compile_native_tokens(enc, ids)'))
    assert runtime_digest(dest)==REVIEWED and runtime_digest(root)==HMT_RUNTIME
    info=dict(scope='detached review-only layout; reviewed runtime package digest matched, not full consumer gate qualification',shared_sha=SHARED,base_sha=BASE,current_runtime=list(HMT_RUNTIME),detached_runtime=list(runtime_digest(dest)),detached_hmt_sha=sha((dest/'detached_hmt.py').read_bytes()),production_qualified=False,wave42_consumer_qualified=False,modified_repository=False)
    (dest/'layout_receipt.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n');return info
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(Path(__file__).resolve().parents[3],a.dest),indent=2,sort_keys=True))

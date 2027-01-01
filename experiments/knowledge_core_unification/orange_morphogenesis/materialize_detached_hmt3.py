"""M444 reviewer-only HMT3 source-layout alternative, not a bypass.
Restore exact previous 233-file native source in disposable copy; relocate
three harmonic core modules byte-exact and one probe with explicitly changed
import path only. Existing native/CI/source records untouched; this tests
old runtime plus explicit experimental calls, not admission of HMT3 package.
"""
from pathlib import Path
import argparse,hashlib,shutil,subprocess,tempfile,json
from .materialize_native_candidate import runtime_digest,REVIEWED
from .materialize_detached_hmt import BASE,OLD_SDR_SHA,NEW_SDR_SHA
from .materialize_detached_hmt2 import MODULES,once
from .materialize_hmt3_rich_candidate import SOURCE
SHARED='04f1bbfe817f6565f7489a4067db6ccef1d57b44'
PINS={**{'core/'+k:v for k,v in MODULES.items()},'core/native_causal_resonance.py':'8461eac466ec57e40be011ae0b58b9663283059589a95bd473236dc89ba0e900','organism/harmonic_native_probe.py':'e96a4c35e03e85dc8ef7a3e4558a7880d73687459de6e313fa7377d846820d45'}
def sha(x):return hashlib.sha256(x).hexdigest()
def prepare(root,dest):
    root=Path(root).resolve(strict=True);raw=Path(dest)
    if raw.exists()or raw.is_symlink():raise ValueError('fresh detached directory required')
    target=raw.resolve()
    if root in target.parents or target in root.parents or not target.parent.is_dir()or runtime_digest(root)!=SOURCE:raise ValueError('exact HMT3 source and isolated destination')
    old=subprocess.check_output(['git','show',BASE+':ziwago/core/sdr.py'],cwd=root)
    if sha(old)!=OLD_SDR_SHA or sha((root/'ziwago/core/sdr.py').read_bytes())!=NEW_SDR_SHA:raise ValueError('source SDR bytes mismatch')
    modules={}
    for rel,pin in PINS.items():
        p=root/'ziwago'/rel
        if p.is_symlink()or sha(p.read_bytes())!=pin:raise ValueError('HMT source changed')
        modules[rel]=p.read_bytes()
    with tempfile.TemporaryDirectory(prefix='.hmt3-detached-review-',dir=target.parent)as tmp:
        stage=Path(tmp)/'copy';stage.mkdir();shutil.copytree(root/'ziwago',stage/'ziwago',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));pkg=stage/'detached_hmt3';pkg.mkdir();(pkg/'__init__.py').write_text('"""Review-only detached HMT3."""\n')
        for rel,raw in modules.items():
            name=Path(rel).name
            if name=='harmonic_native_probe.py':
                text=once(raw.decode(),'from ziwago.core import native_causal_resonance as h','from detached_hmt3 import native_causal_resonance as h');(pkg/name).write_text(text)
            else:(pkg/name).write_bytes(raw)
            (stage/'ziwago'/rel).unlink()
        (stage/'ziwago/core/sdr.py').write_bytes(old);(stage/'tests').mkdir();shutil.copytree(root/'training',stage/'training',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ('train_ziwago_v14_pure_synaptic_dialogue.py','train_ziwago_v9_gpt2vocab.py'):shutil.copy2(root/name,stage/name)
        shutil.copy2(root/'tests/test_v19_spiking_language.py',stage/'tests/test_v19_spiking_language.py')
        for name in ('test_harmonic_microzones.py','test_adaptive_harmonic_morphogenesis.py','test_native_causal_resonance.py'):
            text=(root/'tests'/name).read_text()
            for mod in ('harmonic_microzones','adaptive_harmonic_morphogenesis','native_causal_resonance'):
                before='from ziwago.core import '+mod+' as '
                if before in text:text=once(text,before,'from detached_hmt3 import '+mod+' as ')
            if name=='test_harmonic_microzones.py':text=once(text,'table = enc.compile_harmonic_microzones(ids)','table = h.compile_native_tokens(enc, ids)')
            if name=='test_native_causal_resonance.py':text=once(text,'from ziwago.organism import harmonic_native_probe as n','from detached_hmt3 import harmonic_native_probe as n')
            (stage/'tests'/name).write_text(text)
        assert runtime_digest(stage)==REVIEWED and runtime_digest(root)==SOURCE
        info=dict(scope='isolated review-only alternate source layout; 3 HMT cores exact; 1 probe single relocated import; no new native admission',shared=SHARED,base=BASE,current_runtime=list(SOURCE),detached_runtime=list(REVIEWED),original_source_pins=PINS,detached_probe_sha=sha((pkg/'harmonic_native_probe.py').read_bytes()),production_qualified=False,wave42_consumer_qualified=False,modified_repository=False)
        (stage/'layout_receipt.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n');stage.rename(target)
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(Path(__file__).resolve().parents[3],a.dest),indent=2,sort_keys=True))

"""M372 deterministic minimal detached research review package.
No native payload, source datasets, binary checkpoints, benchmarks or
dependency on full checkout. Preserve repository license and NOTICE.
"""
import argparse,hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
from .verify_detached_typed_core import MODULES,LEXICAL_MODULES,TESTS,LEXICAL_TESTS,NAMESPACE,verify
def digest(b):return hashlib.sha256(b).hexdigest()
def export(out,record_out):
    here=Path(__file__).resolve().parent;repo=here.parents[2];ns='/'.join(NAMESPACE.split('.'))
    with tempfile.TemporaryDirectory(prefix='orange-review-') as tmp:
        base=Path(tmp);test_result=base/'focused.json';verify(test_result,lexical=True);result=json.loads(test_result.read_text());entries={}
        for prefix in ('experiments','experiments/knowledge_core_unification',ns):entries[prefix+'/__init__.py']=b''
        for n in MODULES+LEXICAL_MODULES+TESTS+LEXICAL_TESTS+('verify_detached_typed_core',):entries[ns+'/'+n+'.py']=(here/(n+'.py')).read_bytes()
        for name in ('LICENSE','NOTICE'):
            p=repo/name
            if p.is_file():entries[name]=p.read_bytes()
            else:
                # Sparse research checkout may omit these tracked files.
                # Use the already present local git object, no network fetch.
                env=os.environ.copy();env['GIT_NO_LAZY_FETCH']='1'
                entries[name]=subprocess.run(['git','show','HEAD:'+name],cwd=repo,env=env,capture_output=True,check=True).stdout
            if not entries[name]:raise ValueError('repository license/notice required')
        entries['README.md']=b'''# Orange detached typed + lexical knowledge review package

Research-only source/test closure. No production native runtime, model state, corpus data, protected assets or experimental source-afferent payload. Existing repository license applies. The package is a candidate for selective review, not an installed system.

Dependencies: Python 3.11+, NumPy and SciPy. NumPy >=1.26 has exact lookup fallback for packed scoring; speed measurements use NumPy 2.x native popcount where available. No torch or sklearn required by the cold restore/read lifecycle and isolated tests. Optional fresh FIT training via ObservedProjectionBasis requires sklearn; its train/test-corpus pipeline is not included. Independent charts explicitly refuse full reads if one FIT region is revoked; partial reads are separately marked. The fixture is small synthetic previously FIT-trained geometry, not an actual corpus benchmark.

Run from the extracted directory:
python -m experiments.knowledge_core_unification.orange_morphogenesis.verify_detached_typed_core --lexical --out focused_verify.json

All observed source operations require current owner/source identities. Inferred hierarchy fields and discovery requests are not factual observation or execution permission. Packed/popcount, Merkle lexical pins, degree metadata, owner-scoped leases and staged generation/fast fork are explicit research options, not production defaults. Durable archives require trusted receiver identities; not a native organism checkpoint or WAL.
'''
        entries['requirements.txt']=b'numpy>=1.26\nscipy>=1.11\n'
        entries['focused_reference.json']=test_result.read_bytes()
        manifest=dict(scope='detached review closure only',sources=len(MODULES+LEXICAL_MODULES),test_modules=len(TESTS+LEXICAL_TESTS),files={k:digest(v)for k,v in sorted(entries.items())},focused_tests=result['tests'])
        entries['manifest.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for k,v in sorted(entries.items()):
                z=zipfile.ZipInfo(k,date_time=(1980,1,1,0,0,0));z.compress_type=zipfile.ZIP_DEFLATED;z.external_attr=0o644<<16;archive.writestr(z,v)
        # Re-read complete archive, verify every named digest and run package
        # verifier from a fresh extracted namespace, excluding checkout path.
        dest=base/'extract';dest.mkdir()
        with zipfile.ZipFile(out) as z:
            assert set(z.namelist())==set(entries)
            for k,v in entries.items():assert z.read(k)==v
            z.extractall(dest)
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(str(Path(v).resolve()) for v in env.get('PYTHONPATH','').split(os.pathsep) if v and not (Path(v).resolve()==here or Path(v).resolve() in here.parents))
        child=subprocess.run([sys.executable,'-m',NAMESPACE+'.verify_detached_typed_core','--lexical','--out',str(base/'extracted.json')],cwd=dest,env=env,capture_output=True,text=True,check=True)
        extracted=json.loads((base/'extracted.json').read_text());assert extracted==result
        record=dict(complete=True,scope='deterministic review-only ZIP, exact isolated extracted package test parity',archive_sha256=digest(out.read_bytes()),archive_bytes=out.stat().st_size,source_modules=manifest['sources'],test_modules=manifest['test_modules'],files=len(entries),file_sha256=manifest['files'],focused_tests=result['tests'],native_imports=0,benchmark_imports=0)
        record_out.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');print(record)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--record',type=Path,required=True);a=p.parse_args();export(a.out.resolve(),a.record.resolve())

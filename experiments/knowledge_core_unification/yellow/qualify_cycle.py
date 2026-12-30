"""Local reproducible detached Yellow Y01–Y06 qualification, no network/activation.
Suite-first fresh process imports prevent generic audit.py/benchmark.py collisions.
All actual native artifacts are audited as stored, not claimed to rerun A/B owners.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
YELLOW=ROOT/'yellow'
SUITES=(('yellow','test_y02_audit.py',5),('yellow/y03','test_*.py',10),('yellow/y04','test_audit.py',5),('yellow/y05','test_*.py',11),('yellow/y06','test_*.py',8))
PATHS=('source/frontier','source/zano13/experiments/relational_fiber','source/main/experiments/multidimensional_knowledge/fabric','source/main/experiments/multidimensional_knowledge/fabric/integrated','core','chart','pole_witness','pole_writer','pole_reader','native_pilot','native_pilot/stable_address','context_transport','next_native','yellow/y03','yellow/y05')
MANIFESTS=('yellow/Y02_SHA256SUMS','yellow/y03/SHA256SUMS','yellow/y04/SHA256SUMS','yellow/y05/SHA256SUMS','yellow/y06/SHA256SUMS')
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def check_manifest(relative):
    rows=(ROOT/relative).read_text().splitlines();seen=set()
    for row in rows:
        h,name=row.split('  ',1);p=(ROOT/name).resolve();require(name not in seen and p.is_relative_to(ROOT.resolve())and p.is_file()and hashlib.sha256(p.read_bytes()).hexdigest()==h,f'invalid archive receipt {name}');seen.add(name)
    return len(seen)
def run(directory,args):
    base=ROOT/directory;env=dict(os.environ);env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,(base,REPO,*(ROOT/p for p in PATHS)))))
    return subprocess.run([sys.executable,*args],cwd=base,env=env,text=True,capture_output=True,timeout=180)
def qualify():
    manifests={m:check_manifest(m) for m in MANIFESTS}
    with tempfile.TemporaryDirectory()as d:
        out=Path(d)/'y01.json';proc=run('yellow',['qualify.py','--out',str(out)]);require(proc.returncode==0,proc.stdout+proc.stderr);require(out.read_bytes()==(YELLOW/'qualification.json').read_bytes(),'Y01 receipt changed');y01=json.loads(out.read_text())
    counts={'Y01':y01['test_count']}
    for path,pattern,expected in SUITES:
        r=run(path,['-m','unittest','discover','-s','.','-p',pattern,'-v']);m=re.search(r'^Ran (\d+) tests? in ',r.stderr,re.MULTILINE);require(r.returncode==0 and m is not None and int(m[1])==expected and r.stderr.rstrip().endswith('OK'),path+': '+r.stdout+r.stderr);counts[path]=expected
    return dict(status='YELLOW_CYCLE_COMPONENT_AND_ARCHIVE_PASS',suites=counts,test_count=sum(counts.values()),verified_manifest_files=manifests,actual_new_owner_training=False,execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();require(not a.out.exists(),'unique result');r=qualify()
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2);f.write('\n')
    print(r['status'],r['test_count'])
if __name__=='__main__':main()

"""Named isolated Yellow component suites. No native-owner training or asset fetch."""
import argparse,json,os,re,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parents[1];Y=BASE/'yellow'
COMMON=(ROOT,BASE/'relation_native',BASE/'relation_panel',BASE/'native_pilot',BASE/'native_pilot/stable_address',BASE/'next_native',BASE/'context_transport',BASE/'pole_writer',BASE/'pole_reader',BASE/'pole_witness',BASE/'relation_edge_index',BASE/'fact_trace_bank',Y/'y05',Y/'y08',Y)
SUITES=(
 ('y08','test_*.py',()),('y09','test_basis.py',()),('y10','test_contrast.py',()),('y11','test_index.py',()),('y12','test_phase.py',()),
 ('y13','test_span.py',('y11',)),('y14','test_independence.py',('y11','y13')),('y15','test_pair_credit.py',()),('y17','test_bound.py',()),('y19','test_adaptive.py',('y09','y11','y13','y14')),('tools','test_receipt_archive.py',()))
def run():
    output=[]
    for name,pattern,extras in SUITES:
        p=Y/name;paths=(p,*[Y/e for e in extras],*COMMON)
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        r=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(p),'-p',pattern,'-v'],cwd=p,env=env,capture_output=True,text=True,timeout=240)
        m=re.search(r'^Ran (\d+) tests? in ',r.stderr,re.MULTILINE);n=int(m[1])if m else 0
        ok=r.returncode==0 and n>0 and r.stderr.rstrip().endswith('OK')
        output.append(dict(suite=name,tests=n,passed=ok))
        print(name,n,'PASS'if ok else'FAIL',flush=True)
        if not ok:print(r.stdout+r.stderr,flush=True)
    return dict(status='PASS'if all(r['passed']for r in output)else'FAIL',tests=sum(r['tests']for r in output),suites=output,includes_inherited_repeat_tests=True,native_owner_training=False,release_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    res=run()
    with a.out.open('x')as f:json.dump(res,f,sort_keys=True,indent=2);f.write('\n')
    raise SystemExit(0 if res['status']=='PASS'else 1)

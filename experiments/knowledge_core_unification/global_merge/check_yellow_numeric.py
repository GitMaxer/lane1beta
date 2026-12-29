"""Re-audit the immutable Yellow receipts; tolerate only derived float roundoff.
All original digest checks execute in the original auditor. No native run,
source changes, rewritten historical receipts, or permissive gate changes.
"""
from __future__ import annotations
import gzip, json, math, os, re, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / 'yellow'
CASES = (
    ('.', 'y02_evidence', 'seed2947', 'y02_audit'),
    ('y03', 'evidence', 'seed2963', 'audit'),
    ('y04', 'evidence', 'seed2971-factorized', 'audit'),
    ('y05', 'evidence', 'seed2971-stop_guard', 'audit'),
    ('y06', 'evidence', 'seed2971-pair_guard', 'audit'),
)
ALLOWED = re.compile(r'^/(?:angle_range/[01]|within_key/[^/]+/details/\d+/(?:decoder_read_l2|full_score_l2)|crossed/[^/]+/(?:details/\d+/(?:decoder_read_l2|full_score_l2)|by_pair_type/[^/]+/mean_(?:decoder_read_l2|full_score_l2))|STOP_max_prediction_vs_actual_error|per_role/(?:STOP|ONSET)/max_prediction_vs_actual_error)$')
def compare(actual, prior, path=''):
    if type(actual) is not type(prior): raise AssertionError(f'type mismatch {path}')
    if isinstance(actual, dict):
        if actual.keys() != prior.keys(): raise AssertionError(f'key mismatch {path}')
        return [r for k in sorted(actual) for r in compare(actual[k],prior[k],path+'/'+k)]
    if isinstance(actual,list):
        if len(actual)!=len(prior): raise AssertionError(f'length mismatch {path}')
        return [r for i,(a,b) in enumerate(zip(actual,prior)) for r in compare(a,b,path+'/'+str(i))]
    if actual==prior:return []
    if type(actual) is float and ALLOWED.fullmatch(path) and math.isfinite(actual) and math.isfinite(prior) and math.isclose(actual,prior,rel_tol=0.0,abs_tol=1e-14):
        return [{"path":path,"abs_delta":abs(actual-prior)}]
    raise AssertionError(f'nonqualified mismatch {path}')
def main():
    results=[]
    for sub,evidence,name,module in CASES:
        d=ROOT/sub; src=d/evidence/(name+'.jsonl.gz'); old=json.loads((d/evidence/(name+'.audit.json')).read_text())
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw.jsonl'
            with gzip.open(src,'rb') as f: data=f.read(180*1024**2+1)
            if len(data)>180*1024**2:raise ValueError('raw receipt cap')
            raw.write_bytes(data);env=dict(os.environ,PYTHONPATH=str(d),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            p=subprocess.run([sys.executable,'-c',f'import json,sys; from {module} import audit; print(json.dumps(audit(sys.argv[1]),allow_nan=False))',str(raw)],cwd=d,env=env,text=True,capture_output=True,check=True,timeout=120)
            diffs=compare(json.loads(p.stdout),old)
        results.append(dict(case=name,exact_or_bounded_derived_scalar_only=True,raw_auditor_pass=True,count=len(diffs),max_abs_delta=max((a['abs_delta'] for a in diffs),default=0),differences=diffs))
    print(json.dumps(dict(status='YELLOW_RAW_AND_DISCRETE_EXACT_DERIVED_FLOAT_TOLERANCE_PASS',results=results,execution_permitted=False),indent=2,sort_keys=True))
if __name__=='__main__':main()

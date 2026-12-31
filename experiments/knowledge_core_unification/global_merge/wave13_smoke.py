"""Wave13 scoped detached checks. No native owner or training."""
from pathlib import Path
import os, re, subprocess, sys
BASE=Path(__file__).resolve().parents[1]
SUITES=(
 ("blue-v38","blue_hmce_engineering/v38_address_read_transport","test_read_transport.py",8),
 ("orange-nested","orange_hdc","test_nested_width_binding.py",3),
 ("orange-freshness","orange_hdc","test_scorer_freshness.py",4),
 ("purple-p92","purple_hdvsa_hierarchical_path_v92","test_index.py",7),
 ("zano-rfc32","event_paired_arbitration","test_paired.py",12),
)
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
def run(args, cwd, ev=env):
    p=subprocess.run([sys.executable,*args],cwd=cwd,env=ev,capture_output=True,text=True,timeout=180)
    if p.returncode!=0:raise RuntimeError(p.stdout+p.stderr)
    return p.stdout+p.stderr
def main():
    total=0
    for name,directory,pattern,count in SUITES:
        d=BASE/directory
        out=run(["-m","unittest","discover","-s",str(d),"-p",pattern,"-v"],d)
        n=re.search(r"^Ran (\d+) tests? in ",out,re.M)
        if not n or int(n[1])!=count or not out.rstrip().endswith("OK"):raise RuntimeError(out)
        total+=count
        print(name,count,"PASS",flush=True)
    y=BASE/"yellow"
    paths=[str(y/f"y{n}") for n in (194,208,209,211,212,214,219,220)]
    ye=dict(env,PYTHONPATH=os.pathsep.join(paths+[env.get("PYTHONPATH","")]))
    snippet="import test_opportunity as t; fs=[f for n,f in sorted(vars(t).items()) if n.startswith('test_') and callable(f)]; assert len(fs)==3; [f() for f in fs]; print('3 PASS')"
    if run(["-c",snippet],y/"y220",ye).strip()!="3 PASS":raise RuntimeError("yellow count mismatch")
    total+=3
    print("yellow-y220 3 PASS",flush=True)
    # Exact original ZIP and prior source JSON, independent aggregate only.
    import json
    a=json.loads(run([str(y/"y221/audit.py"),str(y/"y221/ci-result.zip")],y/"y221"))
    if a["status"]!="EXACT_Y220_GITHUB_ARTIFACT_INDEPENDENT_MARGIN_AGGREGATION" or any(a[k]["n"]!=46 for k in ("direct","scalar")):raise RuntimeError("Y221 audit mismatch")
    print("yellow-y221 46 cloned states, two modes: archive audit PASS",flush=True)
    if total!=37:raise RuntimeError("total mismatch")
    print("Wave13: 37/37 PASS; no native activation",flush=True)
if __name__=="__main__":main()

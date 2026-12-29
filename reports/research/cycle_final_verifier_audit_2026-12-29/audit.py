"""Re-run existing artifact verifiers without overwriting experiment results."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE="381f960bfdb0d8831f33953f9edba8ff7b1faa08"
def first_diff(a,b,path="$"):
    if type(a)!=type(b):
        if isinstance(a,(int,float)) and isinstance(b,(int,float)) and a==b:return None
        return path
    if isinstance(a,dict):
        if set(a)!=set(b):return path+".KEYS"
        for k in a:
            d=first_diff(a[k],b[k],path+"."+k)
            if d:return d
        return None
    if isinstance(a,list):
        if len(a)!=len(b):return path+".LENGTH"
        for i,(x,y) in enumerate(zip(a,b)):
            d=first_diff(x,y,f"{path}[{i}]")
            if d:return d
        return None
    return None if a==b else path
def run():
    changed=subprocess.check_output(["git","diff","--name-only",BASE,"HEAD"],cwd=ROOT,text=True).splitlines()
    paths=[ROOT/p for p in changed if p.startswith("reports/research/native_") and Path(p).name in ("verify_results.py","audit.py","verify.py")]
    out={}
    for p in paths:
        name=p.parent.name
        if name=="native_source_behavior_canary_v667":continue  # separate final actual audit
        if name=="native_stop_confidence_v644":
            # Its CLI writes aggregate, so import read only and compute using published functions.
            script=f"""import importlib.util,json
from pathlib import Path
p=Path({str(p)!r})
s=importlib.util.spec_from_file_location('v644',p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
report={{}}
for folder,file,stage in m.SOURCES:
 d=json.loads((m.base.parent/folder/file).read_text());v=d['coupled_arms']['slab_1'][stage]
 report[folder+'/'+stage]=dict(seed=d['seed'],raw=m.summarize(v['result']),variant=m.summarize(v['role_crossover']['guarded']))
print(json.dumps(report))
"""
            cmd=[sys.executable,"-c",script]
        else:
            cmd=[sys.executable,str(p)]
        expect_fail=name=="native_first_loss_trace_v658"
        if expect_fail:
            negative=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=90)
            if negative.returncode==0 or "final storage owner not restored" not in negative.stderr:
                raise ValueError("V658 expected incomplete-root refusal not observed")
            cmd+=["--diagnostic-final-rollback-failure"]
        try:q=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=90)
        except subprocess.TimeoutExpired:
            out[name]={"status":"timeout","expected_incomplete_root_refusal":expect_fail};continue
        if q.returncode!=0:
            out[name]=dict(status="failed",exit=q.returncode,error=q.stderr.splitlines()[-1] if q.stderr else "")
            continue
        try:value=json.loads(q.stdout)
        except json.JSONDecodeError:
            out[name]=dict(status="exit0_nonjson");continue
        saved=p.parent/("DIAGNOSTIC.json" if expect_fail else "AGGREGATE.json")
        equal=None;diff=None
        if saved.exists():
            old=json.loads(saved.read_text())
            equal=value==old
            diff=first_diff(value,old)
        out[name]=dict(status="diagnostic_only" if expect_fail else "verified_exit0",
                       expected_incomplete_root_refusal=expect_fail,reference=saved.name if saved.exists() else None,
                       aggregate_exact_equal=equal,first_difference=diff,
                       recomputation_sha256=hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest())
        print(name,out[name]["status"],equal,diff,file=sys.stderr,flush=True)
    return out
if __name__=="__main__":
    print(json.dumps(run(),indent=2))

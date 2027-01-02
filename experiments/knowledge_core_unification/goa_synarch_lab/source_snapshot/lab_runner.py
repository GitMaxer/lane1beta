"""Portable offline regression/checksum runner for SYNARCH B/C/D GOA lab.
No network, no credentials. Unit tests only by default; no frozen outputs changed.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
GROUPS=(
 ("B01",".",("test_goa_lab",),("ROUTER_SHA256SUMS",),("REPORT_RU.md",),False),
 ("B02","router_b02",("test_router_b02",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("B03","router_b03",("test_router_b03",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("B04","router_b04",("test_router_b04",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("B05","router_b05",("test_router_b05",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("C01","joint_c01",("test_joint_c01",),("SHA256SUMS",),("REPORT_RU.md",),True),
 ("C04","curvature_c04",("test_curvature_lab",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("C05","group_c05",("test_group_lab",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("C06","active_c06",("test_active_lab",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("D01-D03","operator_lab",("test_goa_api","test_factored_count_adapter","test_d03_audit"),("SHA256SUMS","D02_SHA256SUMS","D03_SHA256SUMS"),("REPORT_RU.md","D02_REPORT_RU.md","D03_REPORT_RU.md"),True),
 ("D04","dispatch_d04",("test_dispatch_lab",),("SHA256SUMS",),("REPORT_RU.md",),True),
 ("D05","joint_d05",("test_joint_d05",),("SHA256SUMS",),("REPORT_RU.md",),True),
 ("D06","resilience_d06",("test_resilience_lab",),("SHA256SUMS",),("REPORT_RU.md",),True),
 ("D07","intent_d07",("test_intent_qualifier",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("D08","multiway_d08",("test_multiway_lab",),("SHA256SUMS",),("REPORT_RU.md",),False),
 ("D09","episodic_d09",("test_episodic_lab",),("SHA256SUMS",),("REPORT_RU.md",),False),
)
# No connector/env credential forwarding. Keep only runtime path/temp metadata.
SAFE_ENV=("PATH","HOME","USERPROFILE","SYSTEMROOT","WINDIR","TEMP","TMP","TMPDIR","VIRTUAL_ENV","CONDA_PREFIX","LD_LIBRARY_PATH","DYLD_LIBRARY_PATH","LANG","LC_ALL")
def env():
    out={k:os.environ[k]for k in SAFE_ENV if k in os.environ}
    out.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1")
    return out
# Fail closed on network attempts during test/demo execution. This is a local
# Python audit guard, not a sandbox against malicious imported software.
GUARD='''import sys,runpy
def deny_network(event,args):
    if event.startswith("socket.") and event not in ("socket.__new__",):
        raise RuntimeError("offline runner: network operation denied")
sys.addaudithook(deny_network)
mode=sys.argv[1]
if mode=="tests":
    sys.argv=["unittest","-v",*sys.argv[2:]]
    runpy.run_module("unittest",run_name="__main__")
else:
    path=sys.argv[2]
    sys.argv=[path]
    runpy.run_path(path,run_name="__main__")
'''
def check_manifest(directory,name):
    base=(ROOT/directory).resolve();rows=[]
    for line in (base/name).read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        sha,rel=line.split(None,1);rel=rel.lstrip("*")
        p=(base/rel).resolve()
        # Existing manifests are relative to each laboratory; no arbitrary paths.
        if not p.is_relative_to(ROOT):raise ValueError("manifest path outside lab")
        got=hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else None
        rows.append(dict(file=rel,ok=got==sha))
    return dict(manifest=name,entries=len(rows),ok=all(r["ok"]for r in rows),failed=[r["file"]for r in rows if not r["ok"]])

def subprocess_run(directory,mode,args,timeout):
    t=time.perf_counter()
    p=subprocess.run([sys.executable,"-B","-c",GUARD,mode,*args],cwd=ROOT/directory,env=env(),capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=timeout)
    return p.returncode,p.stdout+p.stderr,time.perf_counter()-t

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--group",action="append",choices=["B","C","D",*[g[0]for g in GROUPS]],help="repeatable group or prefix; defaults all")
    p.add_argument("--verify-only",action="store_true",help="checksum verification, no tests")
    p.add_argument("--skip-pinned",action="store_true",help="skip groups requiring local actual source snapshots; no fetching")
    p.add_argument("--examples",action="store_true",help="also run two non-writing D01 demos")
    p.add_argument("--timeout",type=int,default=180)
    p.add_argument("--receipt",type=Path,help="optional new receipt path; must not exist")
    a=p.parse_args()
    if a.receipt and a.receipt.exists():p.error("receipt already exists; preserve frozen outputs")
    selected=[g for g in GROUPS if not a.group or any(g[0]==x or g[0].startswith(x)for x in a.group)]
    results=[];failed=False
    for name,directory,modules,manifests,reports,pinned in selected:
        row=dict(id=name,directory=directory,reports=list(reports),modules=list(modules),pinned=pinned)
        if pinned and a.skip_pinned:
            row.update(status="skipped_by_flag",tests=0);results.append(row);continue
        try:
            row["checksums"]=[check_manifest(directory,m)for m in manifests]
            if not all(r["ok"]for r in row["checksums"]):raise ValueError("checksum mismatch")
            if a.verify_only:row.update(status="verified_only",tests=0)
            else:
                code,out,seconds=subprocess_run(directory,"tests",modules,a.timeout)
                match=re.search(r"Ran (\d+) tests? in",out);tests=int(match.group(1))if match else 0
                skips=re.search(r"skipped=(\d+)",out);skip=int(skips.group(1))if skips else 0
                row.update(status="pass"if code==0 and match else"fail",tests=tests,skipped=skip,seconds=round(seconds,3),output=out)
                if row["status"]=="fail":failed=True
        except (OSError,ValueError,subprocess.TimeoutExpired)as e:
            row.update(status="fail",tests=0,error=str(e));failed=True
        results.append(row);print(name,row["status"],row["tests"],flush=True)
    examples=[]
    if a.examples and not a.verify_only:
        for directory,script,pinned in (("operator_lab","example.py",False),("operator_lab","pinned_adapter_demo.py",True)):
            if pinned and a.skip_pinned:continue
            code,out,sec=subprocess_run(directory,"example",(script,),a.timeout);examples.append(dict(script=script,returncode=code,output=out,seconds=round(sec,3)));failed|=code!=0
    receipt=dict(python=sys.version.split()[0],platform=sys.platform,groups=results,examples=examples,
                 total_tests=sum(r["tests"]for r in results),passed_tests=sum(r["tests"]-r.get("skipped",0)for r in results if r["status"]=="pass"),
                 skipped_tests=sum(r.get("skipped",0)for r in results),failed=failed,
                 archived_manifests=["operator_lab/D01_PRE_D03_SHA256SUMS","operator_lab/D02_PRE_D03_SHA256SUMS"],
                 authority="detached research only; no network retrieval, execution or HKB write authority")
    print("TOTAL",receipt["passed_tests"],"/",receipt["total_tests"],"passed; failed:",failed)
    if a.receipt:
        with a.receipt.open("x",encoding="utf-8")as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    return int(failed)
if __name__=="__main__":raise SystemExit(main())

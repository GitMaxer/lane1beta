"""Recompute public scalar/manifest qualification; never reconstruct native raw state."""
import argparse,hashlib,json,re
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def req(v,m):
    if not v:raise RuntimeError(m)
def verify_manifest(d,name):
    f=d/name;rows=f.read_text().splitlines();seen=set()
    for line in rows:
        digest,filename=line.split(None,1);filename=filename.strip().lstrip("*")
        req(re.fullmatch(r"[a-f0-9]{64}",digest) and Path(filename).name==filename and filename not in seen,"bounded unique manifest path")
        seen.add(filename);req(sha(d/filename)==digest,"hash mismatch: "+filename)
    return len(rows)
def read_part(root,w,summary="summary.json",manifest="SHA256SUMS",tests=True):
    d=root/f"purple_context_v{w}";n=verify_manifest(d,manifest);p=d/summary;s=json.loads(p.read_text())
    q=s if "physical_ticks"in s else s["candidate"]
    count=0
    if tests and (d/"tests.log").exists():
        log=(d/"tests.log").read_text();m=re.findall(r"Ran (\d+) tests?",log);req(len(m)==1 and log.rstrip().endswith("OK"),"verified focused tests")
        count=int(m[0])
    req(all(type(q[k])is int and q[k]>=0 for k in ("physical_ticks","native_free_calls","sll_updates")),"scalar inventory")
    return dict(wave=w,summary=summary,summary_sha256=sha(p),manifest_sha256=sha(d/manifest),verified_files=n,
                physical_ticks=q["physical_ticks"],native_free_calls=q["native_free_calls"],sll_updates=q["sll_updates"],focused_tests=count,status=s.get("status",q.get("status","aggregate_verified")),release=False)
def verify(root,waves,supplement,supplement26=False):
    parts=[read_part(root,w)for w in waves]
    if supplement:parts.append(read_part(root,24,"supplement_2971_fact.json","SUPPLEMENT.sha256",False))
    if supplement26:parts.append(read_part(root,26,"supplement_fact.json","SUPPLEMENT.sha256",False))
    return dict(status="EXPERIMENTAL_HOUR_SUMMARY",release_permitted=False,waves=parts,completed_wave_count=len(waves),supplemental_replay_count=int(supplement)+int(supplement26),totals={k:sum(r[k]for r in parts)for k in ("physical_ticks","native_free_calls","sll_updates","focused_tests","verified_files")})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=DEFAULT);p.add_argument("--waves",type=str,required=True);p.add_argument("--supplement",action="store_true");p.add_argument("--supplement26",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    waves=[int(x)for x in a.waves.split(",")];req(len(waves)==len(set(waves))and all(19<=w<=99 for w in waves),"unique finite completed waves")
    o=verify(a.root,waves,a.supplement,a.supplement26);a.out.write_text(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n");print(o["totals"])

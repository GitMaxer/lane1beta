"""Cross-run actual receipt comparison against exact archived Y28 controls."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("observer",type=Path);p.add_argument("guarded",type=Path);p.add_argument("isolation",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
root=Path(__file__).parent
def read(path,receipt):
    h=hashlib.sha256();rows=[]
    with path.open("rb")as f:
        for l in f:h.update(l);rows.append(json.loads(l))
    audit=json.load(receipt.open());assert audit["raw_sha256"]==h.hexdigest() and audit["status"].startswith("INDEPENDENT")
    return rows
observer=read(a.observer,root.parent/"y28"/"evidence"/"3461-recovery_observe-repinned.audit.json")
guarded=read(a.guarded,root.parent/"y28"/"evidence"/"3461-recovery_guarded-repinned.audit.json")
isolation=read(a.isolation,root/"evidence"/"3461-recovery_guarded.audit.json")
fields=("actual","ranks","events","receipts","scoped","sidecar_after")
def panel(rows,tag):return {r["key"]:r for r in rows if r["stage"]=="panel"and r["tag"]==tag}
def compare(a,b):return {k:sum(a[s][k]==b[s][k]for s in a)for k in fields}
def phys(rows):return [r["values"]["sha256"]for r in rows if r["stage"]=="physical_receipt"]
ps=phys(isolation);assert ps==phys(observer)==phys(guarded)
out=dict(status="EXACT_Y32_REFERENCE_COMPARISON_PASS",physical_block_hashes=len(ps),physical_ticks=18432,observer_vs_fallback=compare(panel(observer,"post"),panel(isolation,"fallback_all")),observer_vs_full_ablation=compare(panel(observer,"post"),panel(isolation,"full_swr_ablation")),guarded_vs_stock=compare(panel(guarded,"post"),panel(isolation,"post")),execution_permitted=False)
assert all(n==18 for k in ("observer_vs_fallback","observer_vs_full_ablation","guarded_vs_stock")for n in out[k].values())
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(out)

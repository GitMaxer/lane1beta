"""Recompute the sealed Purple archives; no physiology or decoder execution."""
from pathlib import Path
from hashlib import sha256
import json
import tempfile
import unittest

P=Path(__file__).resolve().parent
BASE=P.parent
def digest(b):return sha256(b).hexdigest()
def strict(raw):return json.loads(raw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))

def read_part(manifest,entry):
    name=entry["file"]
    if type(name)is not str or Path(name).name!=name:
        raise ValueError("nonlocal evidence path")
    data=(manifest.parent/name).read_bytes()
    if digest(data)!=entry["sha256"] or ("bytes" in entry and len(data)!=entry["bytes"]):
        raise ValueError("changed evidence part")
    return data

def raw_manifest(manifest):
    obj=strict(manifest.read_bytes())
    raw=b"".join(read_part(manifest,r)for r in obj["parts"])
    if digest(raw)!=obj["raw_sha256"] or ("raw_bytes" in obj and len(raw)!=obj["raw_bytes"]):
        raise ValueError("changed archived receipt")
    return raw

def structured_manifest(manifest):
    obj=strict(manifest.read_bytes())
    parts={name:strict(read_part(manifest,r))for name,r in obj["parts"].items()}
    summary=parts["summary"];r=summary["result"]
    r["credit"]=[x for k in sorted(parts)if k.startswith("credit-")for x in parts[k]]
    r["records"]=[x for k in sorted(parts)if k.startswith("records-")for x in parts[k]]
    r["evaluations"]=[]
    for k in sorted(parts):
        if not k.startswith("eval-")or len(k.split("-"))!=2:continue
        row=parts[k];row["groups"]={v.removeprefix(k+"-"):parts[v]for v in sorted(parts)if v.startswith(k+"-")}
        r["evaluations"].append(row)
    data=summary["meta"]|{"result":r}
    canonical=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    full=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if digest(canonical)!=obj["canonical_sha"] or digest(full)!=obj["original_sha"]:
        raise ValueError("structured receipt reconstruction differs")
    return full

def exact(r):
    return r["actual"]==r["target"]and r["eos"]is True and r["finish"]=="learned_eos"

def retention(before,after):
    a={r["source"]:r for r in before};b={r["source"]:r for r in after}
    if set(a)!=set(b) or len(a)!=len(before) or len(b)!=len(after):raise ValueError("source panel mismatch")
    if any(a[k]["target"]!=b[k]["target"]for k in a):raise ValueError("target panel mismatch")
    return sum(exact(v)for v in a.values()),sum(exact(a[k])and exact(b[k])for k in a)

class ArchivedEvidence(unittest.TestCase):
    def test_p367_all_sealed_ledger_rows_and_components(self):
        ledger=strict((P/"PHYSICAL_LEDGER.json").read_bytes());archive={}
        parts=0
        for manifest in P.rglob("*MANIFEST.json"):
            d=strict(manifest.read_bytes())
            if type(d.get("parts"))is list:
                # Row-sliced semantic archives carry a receipt for original JSON,
                # not a literal concatenation. Verify each component, but only
                # reconstruct byte-sliced archives used by the physical ledger.
                parts+=len(d["parts"])
                if any("rows" in r for r in d["parts"]):
                    for entry in d["parts"]: read_part(manifest,entry)
                    if manifest.name.startswith("pa-"):
                        data=d["summary"];r=data["result"]
                        for k in ("records","credit","evaluations"):
                            key=k if k!="evaluations" else "evaluation"
                            rows=[strict(read_part(manifest,e))for e in d["parts"] if "-"+key+"-" in e["file"]]
                            r[k]=rows if k=="evaluations" else [x for part in rows for x in part]
                        raw=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
                        self.assertEqual(digest(raw),d["raw_sha256"]);archive[digest(raw)]=raw
                else:
                    raw=raw_manifest(manifest);archive[digest(raw)]=raw
        self.assertGreater(parts,20)
        for f in P.rglob("*.json"):
            if not f.name.endswith("MANIFEST.json"):
                blob=f.read_bytes();archive[digest(blob)]=blob
        total=0;rows=0
        for group in ledger["groups"].values():
            subtotal=0
            for row in group["rows"]:
                item=strict(archive[row["sha256"]]);ticks=item.get("physical_ticks",item.get("result",{}).get("physical_ticks"))
                self.assertEqual(ticks,row["physical_ticks"]);subtotal+=ticks;rows+=1
            self.assertEqual(subtotal,group["physical_ticks"]);total+=subtotal
        self.assertEqual((rows,total),(44,15401))
        self.assertEqual(total,ledger["actual_flat_physical_ticks"])
        component=0
        for row in ledger["component_oracles"]:
            x=strict(archive[row["sha256"]]);ticks=sum(v["native_ticks"]for v in x["rows"])
            self.assertEqual(ticks,row["native_integrate_ticks"]);component+=ticks
        self.assertEqual(component,2560)
        self.assertEqual(component,ledger["native_component_integrate_ticks"])
    def test_p389_actual_content_eos_and_old_b_retention(self):
        outcomes={}
        for prefix in ("new-context-fallback-12047","isolated-context-fallback-12047"):
            d=strict(raw_manifest(P/"evidence3"/(prefix+"-MANIFEST.json")))["result"]
            before=d["evaluations"][0]["groups"];b0=d["evaluations"][1]["groups"]["confirm"]
            post=d["evaluations"][2]["groups"];transfer=d["evaluations"][3]["groups"];b1=d["evaluations"][4]["groups"]["confirm"]
            old=retention(before["old"],post["old"]);a=retention(before["monitor"],post["monitor"]);b=retention(b0,b1)
            new=post["new"]+transfer["held"]+transfer["fresh"]
            outputs=dict(old=old,a=a,b=b,complete=sum(exact(r)for r in new),content=sum(r["actual"]==r["target"]for r in new),n=len(new),
                         negatives=sum(not r["actual"] and r["eos"]is True and r["finish"]=="learned_eos" for r in transfer["negative"]))
            self.assertEqual(outputs["n"],28);self.assertEqual(outputs["negatives"],4)
            outcomes[prefix]=outputs
        self.assertEqual(outcomes["new-context-fallback-12047"],dict(old=(6,5),a=(6,6),b=(5,4),complete=28,content=28,n=28,negatives=4))
        self.assertEqual(outcomes["isolated-context-fallback-12047"],dict(old=(6,6),a=(6,6),b=(5,5),complete=26,content=28,n=28,negatives=4))
    def test_p348_six_predeclared_owner_denominator(self):
        pkg=BASE/"purple_vsa2_prospective_owner_p348"
        seeds=(12101,12107,12109,12113,12119,12143);eligible=0
        for seed in seeds:
            raw=(pkg/f"{seed}.json").read_bytes();r=strict(raw)
            confirm=(pkg/f"{seed}-B-sealed.json").read_bytes();self.assertEqual(digest(confirm),r["confirmation_sha"])
            self.assertEqual(strict(confirm)["state"],r["final_pin"]);self.assertEqual(r["seed"],seed)
            self.assertEqual(len(r["waves"]),16)
            counts={g:sum(x["free_ids"]==x["target"] and x["free_eos"]is True and x["finish"]=="learned_eos" for x in rows)for g,rows in r["evaluations"][-1]["groups"].items()}
            self.assertEqual(counts,r["evaluations"][-1]["scores"])
            eligible+=counts=={"old":6,"monitor":6}
        self.assertEqual(eligible,0)
    def test_p353_actual_sparse_replay_all_six(self):
        from ..purple_vsa2_transactional_sparse_pa_p353.replay import replay
        objs=[];positive=0;total=0
        with tempfile.TemporaryDirectory()as root:
            for seed in (12101,12107,12109,12113,12119,12143):
                dir="purple_vsa2_live_pa_repair_p352" if seed in (12109,12119) else "purple_vsa2_complete_owner_denominator_p360"
                raw=structured_manifest(BASE/dir/f"{seed}-pa-MANIFEST.json")
                f=Path(root)/f"{seed}.json";f.write_bytes(raw);a=replay(f)
                self.assertEqual(a["same_tau"],a["updates"]);self.assertEqual(a["exact_dense_bank"],a["updates"])
                self.assertEqual(a["final_dense_sha"],a["expected_final_sha"]);self.assertEqual(a["support"],3)
                objs.append(a)
                result=strict(raw)["result"];final=result["evaluations"][-2]["groups"];confirm=result["evaluations"][-1]["groups"]["confirm"]
                rows=final["old"]+final["monitor"]+confirm;total+=len(rows);positive+=sum(exact(r)for r in rows)
        self.assertEqual(sum(r["updates"]for r in objs),196)
        self.assertEqual((positive,total),(78,108))

if __name__=="__main__":unittest.main()

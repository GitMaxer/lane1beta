"""Independent audit of actual empty eligibility proof and native parity."""
import argparse,copy,gzip,hashlib,json,statistics,math
from pathlib import Path
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS

def audit(raw):
    assert not raw["G3_tested"] and not raw["release_permitted"]
    rows=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24
        out={}
        for mode,arms in f["arms"].items():
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored","fit","admission","selected","protected","update","projector","anchor")}
            one["rows"]=arms
            out[mode]=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
        ref,pruned=f["arms"]["reference"],f["arms"]["pruned"]
        known_counts=[0,0];empty_counts=[0,0];scoped_calls=0
        for r,q in zip(ref,pruned,strict=True):
            assert all(r[k]==q[k] for k in ("key","world","expected","target"))
            for k in ARMS:
                a=copy.deepcopy(r["arms"][k]);b=copy.deepcopy(q["arms"][k])
                assert a.pop("prune_empty_scope") is False and b.pop("prune_empty_scope") is True
                for st in ("first","second"):
                    p,s=a[st],b[st]
                    if p is None:assert s is None;continue
                    empty=not p["decision"]["allowed_ids"]
                    for x,y in zip(p["receipts"],s["receipts"],strict=True):
                        if "actual_ids" in x:
                            scoped_calls+=1;i=x.pop("actual_inspected_records");j=y.pop("actual_inspected_records")
                            assert type(i) is int and i>=0
                            assert j==(0 if empty else i)
                            if empty:assert not x["actual_ids"] and not y["actual_ids"]
                            dest=empty_counts if empty else known_counts;dest[0]+=i;dest[1]+=j
                    for x,y in zip(p["cues"],s["cues"],strict=True):
                        i=x.pop("actual_inspected_at_cue");j=y.pop("actual_inspected_at_cue")
                        assert j==(0 if empty else i)
                    assert p==s
                assert a==b
        for k in ARMS:
            a,b=out["reference"]["arms"][k],out["pruned"]["arms"][k]
            assert {x:v for x,v in a.items() if x!="inspected_records"}=={x:v for x,v in b.items() if x!="inspected_records"}
        assert known_counts[0]==known_counts[1] and empty_counts[1]==0
        rows.append(dict(seed=f["seed"],arms=out,known_inspected=known_counts,empty_inspected=empty_counts,direct_calls=scoped_calls,timing=f["timing"]))
    return rows

def audit_scale(raw):
    assert not raw["G3_tested"] and not raw["release_permitted"]
    rows=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==f["load"] in (32,64)
        records=[]
        for r in f["records"]:
            a,b=r["reference"],r["pruned"];dec=a["decision"]
            assert dec==b["decision"] and a["expansions"]==b["expansions"] and len(a["rows"])==len(b["rows"])==r["n"]
            empty=not dec["allowed_ids"]
            assert empty==(r["label"]!="known")
            counts=[0,0]
            for x,y in zip(a["rows"],b["rows"],strict=True):
                assert x["ppr"]==y["ppr"]
                direct1,direct2=x["direct"],y["direct"]
                assert all(direct1[k]==direct2[k] for k in direct1 if k not in ("inspected_records","speedup_vs_flat_scan"))
                if empty:
                    assert not direct1["top_episode_ids"] and not x["ppr"]["ranked_episode_ids"] and direct2["inspected_records"]==0 and direct2["speedup_vs_flat_scan"] is None
                else:assert direct1==direct2
                counts[0]+=direct1["inspected_records"];counts[1]+=direct2["inspected_records"]
            for x,y in zip(a["receipts"],b["receipts"],strict=True):
                if "actual_ids" in x:
                    assert x["actual_ids"]==y["actual_ids"]
                    assert y["actual_inspected_records"]==(0 if empty else x["actual_inspected_records"])
                else:assert x==y
            for key in ("reference","pruned"):assert len(r["timings"][key])==3 and all(math.isfinite(x) and x>0 for x in r["timings"][key])
            records.append(dict(label=r["label"],mode=r["mode"],n=r["n"],inspected=counts,empty=empty,
                    median_seconds={k:statistics.median(v) for k,v in r["timings"].items()}))
        rows.append(dict(seed=f["seed"],load=f["load"],training_ticks=f["training_ticks"],records=records))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--scale",action="store_true");a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=(audit_scale if a.scale else audit)(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_EMPTY_SCOPE_PRUNING_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r.get("known_inspected"),r.get("empty_inspected"),r.get("direct_calls"),r.get("records"),flush=True)
if __name__=="__main__":main()

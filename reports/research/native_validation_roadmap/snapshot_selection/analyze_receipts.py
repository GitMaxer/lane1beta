"""Historical receipt reanalysis ONLY. No native imports or new measurements."""
import argparse,hashlib,io,json,tarfile,statistics
from pathlib import Path
from snapshot_selection import Item,solve,baseline

ARCHIVE_SHA="7aced5d18d2bf711c4b860fe25b62325e4986e5e6b5e1d9938cc9e88bd92fa58"
PILOT_SHA="46db9034ad68704e628214aafda01cfa43c5a0af8d695b8a4151b8cf57493ee9"
MiB=1048576
NAMES=("codec-stock-pilot.jsonl","codec-stock2-pilot.jsonl","codec-stock-full.jsonl",
       "codec-stock2-full.jsonl","codec-raw-full.jsonl")
def load(path):
    b=path.read_bytes()
    if len(b)!=46630 or hashlib.sha256(b).hexdigest()!=ARCHIVE_SHA:raise ValueError("archive pin")
    rows={}
    with tarfile.open(fileobj=io.BytesIO(b),mode="r:gz") as t:
        for name in NAMES:
            m=t.getmember(name)
            if not m.isfile() or not 1<=m.size<=100000:raise ValueError("bad member")
            v=t.extractfile(m).read()
            if name==NAMES[0] and hashlib.sha256(v).hexdigest()!=PILOT_SHA:raise ValueError("pilot pin")
            rows[name]=[json.loads(l) for l in v.splitlines()]
    return rows

def analyze(rows):
    micros=[j for j in rows[NAMES[0]] if j["stage"]=="micro"]
    assert len(micros)==48 and all(j["exact"] for j in micros)
    grouped={}
    for m in micros:
        key="/".join(map(str,m["path"]))
        assert m["codec"] not in grouped.setdefault(key,{})
        grouped[key][m["codec"]]=m
    assert len(grouped)==8 and all(len(g)==6 for g in grouped.values())
    items=[];pairs=[]
    for key,g in sorted(grouped.items()):
        z,r=g["zlib1"],g["raw"]
        assert z["raw_sha256"]==r["raw_sha256"] and z["shape"]==r["shape"]==[512,512]
        assert z["raw_bytes"]==r["raw_bytes"]==r["payload_bytes"]==MiB
        p_ns=round((z["encode_s"]+z["decode_s"])*1e9)
        r_ns=round((r["encode_s"]+r["decode_s"])*1e9)
        items.append(Item(key,MiB,z["payload_bytes"],p_ns,r_ns))
        pairs.append({"key":key,"zlib1_observed":z,"raw_observed":r,"benefit_ns":p_ns-r_ns})
    caps={}
    for cap in range(9):
        cap_bytes=cap*MiB
        caps[str(cap_bytes)]={"exact":solve(items,cap_bytes),**{mode:baseline(items,cap_bytes,mode)
                for mode in ("all_or_none","uniform_first_fit","greedy_density")}}
    assert all(v["exact"]==v["greedy_density"] for v in caps.values())
    sensitivity={}
    for percent in (0,5,10,20,30):
        # Independent adverse perturbation of each measured round-trip:
        # lower packed-cost, upper raw-cost. Scenario, not confidence interval.
        pert=[Item(i.key,i.raw_bytes,i.compressed_bytes,
                   i.packed_ns*(100-percent)//100, (i.raw_ns*(100+percent)+99)//100) for i in items]
        sensitivity[str(percent)]={str(cap*MiB):solve(pert,cap*MiB) for cap in (1,2,4,8)}
    end={}
    for name in NAMES:
        j=rows[name];tr=[x for x in j if x["stage"]=="trial"]
        assert len(tr)==4 and all(x["exact_restore"] for x in tr)
        end[name]=[{"index":x["index"],"cache_phase":x["cache_phase"],"eval_s":x["eval_s"],
                    "eval_plus_receipt_s":x["eval_plus_receipt_s"],"codec":x["codec"],
                    "raw_budget":x["raw_budget"],"sample_peak_rss_bytes":x["rss_sample_peak_bytes"],
                    "codec_fraction_eval":(x["codec"]["pack_s"]+x["codec"]["unpack_s"])/x["eval_s"],
                    "codec_fraction_plus_receipt":(x["codec"]["pack_s"]+x["codec"]["unpack_s"])/x["eval_plus_receipt_s"]}
                   for x in tr]
    warm={}
    for key,tr in end.items():
        w=[x for x in tr if x["cache_phase"]=="warm"]
        assert len(w)==3
        warm[key]={k:statistics.median(x[k] for x in w) for k in (
            "eval_s","eval_plus_receipt_s","codec_fraction_eval","codec_fraction_plus_receipt","sample_peak_rss_bytes")}
        warm[key]["codec_median_ns"]=round(statistics.median((x["codec"]["pack_s"]+x["codec"]["unpack_s"])*1e9 for x in w))
    return {"schema":"detached-snapshot-selection.v1","source_historical_commit":"5d2774dd99677c881d367152a816d39e40c0d6fb",
            "source_current_commit":"4aa429014f4a06ddc96b5140081389e98d477b6b",
            "archive_sha256":ARCHIVE_SHA,"micro_member_sha256":PILOT_SHA,
            "conditional_storage_note":"Eight distinct observed object paths; storage identities/versions not recorded. Conditional independent 1 MiB items for cost-only replay. No native admission.",
            "time_note":"One guarded packet encode+decode per observed item; not native clone timing, no multiplication by unobserved lifetime counts.",
            "pairs":pairs,"conditional_budget_bytes":caps,"adverse_timing_scenarios_percent":sensitivity,
            "historical_end_to_end":end,"historical_warm_medians":warm}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);a=p.parse_args()
    print(json.dumps(analyze(load(a.archive)),sort_keys=True,indent=2,allow_nan=False))


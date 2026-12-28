"""Cross-source pinned ordinary native parity/paired elapsed-time audit."""
import argparse,json,statistics
from pathlib import Path
def audit(rows):
    assert set(rows)=={"523","541","547"}
    samples=[];training=[];evaluation=[];sources={}
    for seed,arms in rows.items():
        a,b=arms["base"],arms["current"]
        for mode,r in arms.items():
            assert int(seed)==r["seed"] and r["own_exact_restored"]
            sources.setdefault(mode,set()).add(r["source_sha256"])
        for key in ("seed","origin_sha","normalized_sha","normalization_paths","actual_training_ticks","evaluation_ticks","quiet_sha","native_results","native_results_sha"):
            assert a[key]==b[key],(seed,key)
        assert len(a["steps"])==len(b["steps"])
        for x,y in zip(a["steps"],b["steps"],strict=True):
            assert {k:v for k,v in x.items() if k!="seconds"}=={k:v for k,v in y.items() if k!="seconds"}
        for path in a["normalization_paths"]:
            stamp=len(path)==4 and path[:2]==["core","language_memory_records"] and type(path[2]) is int and path[3]=="observed_at"
            identity=len(path)==7 and path[:4]==["core","_apical_episode_cache","memory_stamp","items"] and type(path[4]) is int and path[5]=="items" and path[6] in (1,2,5)
            assert stamp or identity
        tr=b["train_seconds"]/a["train_seconds"];ev=b["evaluation_seconds"]/a["evaluation_seconds"]
        training.append(tr);evaluation.append(ev)
        samples.append(dict(seed=int(seed),order=["current","base"] if seed=="541" else ["base","current"],
             actual_train_ticks=a["actual_training_ticks"],actual_eval_ticks=a["evaluation_ticks"],normalized_sha=a["normalized_sha"],result_sha=a["native_results_sha"],
             base_train_seconds=a["train_seconds"],current_train_seconds=b["train_seconds"],base_eval_seconds=a["evaluation_seconds"],current_eval_seconds=b["evaluation_seconds"],
             training_ratio=tr,evaluation_ratio=ev))
    assert all(len(s)==1 for s in sources.values())
    assert sources["base"]!=sources["current"]
    return dict(status="AUDITED_CROSS_SOURCE_DEFAULT_NATIVE_PARITY",source_sha256={k:next(iter(v)) for k,v in sources.items()},samples=samples,
                median_paired_train_ratio=statistics.median(training),median_paired_eval_ratio=statistics.median(evaluation),
                G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["paired"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

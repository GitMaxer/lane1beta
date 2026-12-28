"""Audit genuine equal-presentation paired second recovery controls."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_epistemic_transfer_audit import state_reference

def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["geometry"]==[4,256,2] and f["record_count"]==24
        assert len(f["rows"])==8
        rollouts=ticks=frames=0;zones=set();pairs=[]
        for r in f["rows"]:
            first=r["first"];second=r["second"]
            assert first["mode"]=="native" and len(first["warm"])==4
            if second:
                assert set(second)=={"native","expand"} and not first["cues"][0]["supported"]
                a,b=second["native"],second["expand"]
                assert a["anchor_before"]==b["anchor_before"]
                assert a["outer_after_first"]==b["outer_after_first"]==first["anchor_after"]
                assert len(a["warm"])==len(b["warm"])==8
                assert [(z["tick"],z["token_index"],z["q_sha"]) for z in a["warm"]]==[(z["tick"],z["token_index"],z["q_sha"]) for z in b["warm"]]
                assert a["warm"][0]["tick"]==first["warm"][-1]["tick"]+1
                assert a["warm"][0]["q_sha"]==first["warm"][0]["q_sha"]
                assert a["decision"]==b["decision"]==first["decision"]
            else:assert first["cues"][0]["supported"]
            stages={"first":first,**second}
            summary={}
            for name,stage in stages.items():
                rollouts+=1;ticks+=len(stage["warm"])+stage["free"]["physical_ticks"]
                assert len(stage["observed"])==len(stage["cues"])==len(stage["free"]["raw_decisions"])
                for o,c,d in zip(stage["observed"],stage["cues"],stage["free"]["raw_decisions"],strict=True):
                    assert c["state"]==state_reference(c)
                    assert c["scope_status"]==stage["decision"]["status"]
                    assert o["eventful"]==d["eventful"] and o["logits_sha256"]==d["raw_logits_sha256"]
                    assert o["sources"]==c["source_ids"] and set(o["sources"])<=set(stage["decision"]["allowed_ids"])
                    assert c["supported"]==bool(o["sources"] and o["episodic_norm"]>1e-8)
                    if o["eventful"]:assert int(o["vocab"][np.argmax(o["logits"])])==d["argmax"]
                    assert [x["tick_id"] for x in d["delivery"]["frames"]]==o["ticks"]
                    for frame in d["delivery"]["frames"]:
                        assert frame["destination_cells"]==256 and len(frame["active_zones"])<=2
                        zones.update(frame["active_zones"]);frames+=1
                c=stage["cues"][0]
                calls=[z for z in stage["receipts"] if "actual_ids" in z]
                assert not c["gate_attempts"] or calls
                if stage["mode"]=="native":assert all(not x["added"] for x in stage["expansions"])
                summary[name]=dict(state=c["state"],gate_attempts=c["gate_attempts"],supported=c["supported"],
                    direct_calls=len(calls),inspected_records=sum(z["actual_inspected_records"] for z in calls),
                    decision_ids=stage["free"]["decision_ids"],output=stage["free"]["observed_output"],completed_correct=stage["free"]["completed_correct"])
            pairs.append(dict(key=r["key"],world=r["world"],known=r["expected"] is not None,stages=summary))
        results.append(dict(seed=f["seed"],rollouts=rollouts,physical_ticks=ticks,decoder_frames=frames,zones=sorted(zones),pairs=pairs))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_YOKED_RECOVERY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],[(x["key"],x["world"],{m:z["state"] for m,z in x["stages"].items()}) for x in r["pairs"]])
if __name__=="__main__":main()

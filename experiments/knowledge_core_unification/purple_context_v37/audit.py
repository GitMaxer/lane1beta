"""Actual six-wave matched replay and paired availability."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from variant_audit import signature,wave_records
from audit import aggregate,initial_signature
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--candidate",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=json.loads(a.candidate.read_text());p=json.loads(a.prior.read_text());assert len(d["waves"])==len(p["waves"])==6 and d["pristine"]==p["pristine"]and initial_signature(d)==initial_signature(p)
    assert all(signature(x)==signature(y)for x,y in zip(wave_records(a.candidate),wave_records(a.prior)))
    def sig(q):return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],z["ranks"],z["scoped"])for z in q]
    for k in ("initial","A6","negative"):assert sig(d["panels"][k])==sig(p["panels"][k])
    o=dict(status="EXPOSED_A144_RECOVERY_DIAGNOSTIC",release=False,physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in d["panels"].values()for z in q),native_free_calls=sum(len(q)for q in d["panels"].values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:aggregate(q)for k,q in d["panels"].items()},same_six_wave_receipts=True,mandatory_prior_complete=True)
    a.out.write_text(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
    for k in ("A6","recover"):print(k,o["panels"][k])

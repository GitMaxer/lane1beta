"""Audit geometry, exact native receipts and independent held ranking."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json
from pathlib import Path
from tools.probes.cam_observation_curriculum_audit import audit_fixture,unscoped
from ziwago.organism.trainer_handoff import runtime_source_sha256

MODES=("clean_repeat","sphere_independent","sphere_antithetic","low_phase_independent","low_phase_antithetic")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    with gzip.open(a.prior_dev,"rt") as s:dev=json.load(s)
    assert runtime_source_sha256()==raw["source_sha256"]==dev["source_sha256"]
    assert hashlib.sha256(a.prior_dev.read_bytes()).hexdigest()==raw["prior_dev_sha256"]
    assert dev["policies"]==raw["policies"]
    metrics=defaultdict(Counter);calibration=defaultdict(list)
    audit=[audit_fixture(f,raw["policies"],metrics,calibration,modes=MODES,geodesic=True) for f in raw["held"]]
    combined=defaultdict(Counter)
    for k,v in metrics.items():combined[k[3:]].update(v)
    for row in raw["summary"]:
        v=combined[(row["mode"],row["stage"],row["channel"],row["group"],row["noise"])]
        assert v["n"]==row["n"]
        for key,prefix in (("guarded","g"),("unguarded","u")):
            assert all(v[prefix+"_"+field]==val for field,val in row[key].items())
    result=dict(source_sha256=raw["source_sha256"],raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                fixtures=audit,unscoped_replayed_ticks=unscoped(raw["held"][0],modes=MODES),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],mode=k[3],stage=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(mode=k[0],stage=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["actual_training_ticks"] for x in audit),"writes",sum(x["reads"] for x in audit),"reads",result["unscoped_replayed_ticks"],"unscoped replay ticks")
if __name__=="__main__":main()

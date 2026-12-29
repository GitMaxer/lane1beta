"""Independent actual field, protected sign and matched-mass audit."""
import argparse,gzip,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
from tools.probes.cam_ca3_dose_audit import fixture,unscoped_native_replay,compare_parent_native
from ziwago.organism.trainer_handoff import runtime_source_sha256

MODES=("adaptive","native","field_deficit","field_uniform","field_shuffled",
       "field_protected","protected_uniform","protected_shuffled")
YOKES={"field_uniform":"field_deficit","field_shuffled":"field_deficit",
       "protected_uniform":"field_protected","protected_shuffled":"field_protected"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    with gzip.open(a.prior_dev,"rt") as s:dev=json.load(s)
    assert runtime_source_sha256()==raw["source_sha256"]
    assert hashlib.sha256(a.prior_dev.read_bytes()).hexdigest()==raw["prior_dev_sha256"]
    assert raw["policies"]==dev["policies"]
    metrics=defaultdict(Counter)
    audits=[fixture(f,raw["policies"],metrics,modes=MODES,yokes=YOKES) for f in raw["held"]]
    combined=defaultdict(Counter)
    for k,v in metrics.items():combined[k[3:]].update(v)
    for row in raw["summary"]:
        v=combined[(row["mode"],row["stage"],row["channel"],row["group"],row["noise"])]
        assert v["n"]==row["n"]
        for key,prefix in (("guarded","g"),("unguarded","u")):
            assert all(v[prefix+"_"+field]==val for field,val in row[key].items())
    result=dict(source_sha256=raw["source_sha256"],raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                fixtures=audits,native_unscoped_ticks=unscoped_native_replay(raw["held"][0]),
                parent_compatibility=compare_parent_native(raw["held"]),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],mode=k[3],stage=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(mode=k[0],stage=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["training_ticks"] for f in audits for x in f["arms"].values()),"actual training ticks",
        sum(f["read_ticks"] for f in audits),"actual read ticks",result["native_unscoped_ticks"],"unscoped native ticks")

if __name__=="__main__":main()

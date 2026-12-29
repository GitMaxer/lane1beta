"""Fresh fixed comparison: recurrent deficit and robust prefix-sign protector."""
from __future__ import annotations
import argparse,gzip,hashlib,json
from pathlib import Path
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_ca3_dose_probe import make_fixture
from tools.probes.cam_observation_curriculum_probe import GEOMETRIES,SCENARIOS,NOISE,dump,records,counts

MODES=("adaptive","native","field_deficit","field_uniform","field_shuffled",
       "field_protected","protected_uniform","protected_shuffled")
SEEDS=(2437,2441,2447)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"]
    print("LOCKED prior thresholds",{k:v["best"] for k,v in ps.items()},flush=True)
    held=[make_fixture(s,w,n,c,source,modes=MODES) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention"):
            for channel in ("raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_CA3_FIELD_DEFICIT_DOSE_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)

if __name__=="__main__":main()

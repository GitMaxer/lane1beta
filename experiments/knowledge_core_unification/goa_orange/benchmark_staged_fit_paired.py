"""Paired same-run timing, first declared split only, alternate order."""
import argparse,json
from pathlib import Path
from . import benchmark_staged_fit_selection as b
from .risk_compute_selection import fit_outer,risk_table,decide

def main():
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);a=p.parse_args()
    base=b.timed_staged;rows=[]
    def pair(X,Y,g,*,task,compact_rank,tolerance,scale_reference=None):
        def staged():return base(X,Y,g,task=task,compact_rank=compact_rank,tolerance=tolerance,
                                 scale_reference=scale_reference)
        def nested():return fit_outer(X,Y,g,task=task,compact_rank=compact_rank,scale_reference=scale_reference)
        if len(rows)%2==0:
            s,d,dms=staged();n=nested();order="staged_first"
        else:
            n=nested();s,d,dms=staged();order="nested_first"
        # Staged final model must be exact same corresponding FIT candidate;
        # fallback selects exactly the old policy. Early-stop may differ,
        # but not in candidate numerics or CAL protocol.
        if s.decision.model is not None:
            assert s.decision.fit_risk==risk_table(n,tolerance)[s.decision.model]
        if not s.mean_only:assert s.decision.model==decide(n,tolerance,"cost_full").model
        rows.append(dict(task=task,index=len(rows),mean_only=s.mean_only,order=order,
                         fit_groups=len(n.group_ids),staged_ms=s.fit_ms,nested_ms=n.fit_ms,
                         direct_ms=dms,mean_probe_ms=s.mean_probe_ms,
                         expensive_folds=s.expensive_folds,full_folds=n.outer_training_fits+1))
        return s,d,dms
    b.HSEEDS=b.HSEEDS[:1];b.WSEEDS=b.WSEEDS[:1];b.timed_staged=pair
    b.hapt(a.hapt);b.wisdm(json.loads(a.descriptors.read_bytes()))
    print(json.dumps(dict(version="goa.fit-staged.paired.v1",rows=rows),indent=2,sort_keys=True))

if __name__=="__main__":main()

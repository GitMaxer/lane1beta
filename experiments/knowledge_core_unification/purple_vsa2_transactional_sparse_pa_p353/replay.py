"""Reapply completed P352 native PA receipts, not physical training."""
import json, sys, time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .bank import Bank, digest
def replay(path):
    raw=Path(path).read_bytes();obj=json.loads(raw);r=obj["result"]
    if r["arm"]!="pa":raise ValueError("PA receipts required")
    b=Bank(digest(["historical-replay",r["pin"]]))
    exact=0;tau_exact=0;clipped=0;maxnorm=0.;rows=r["credit"]
    started=time.perf_counter()
    for c in rows:
        prior=b.snapshot()
        credit=b.issue(owner=b.owner,expected=prior.sha,source=c["source"],phase=c["pos"],target=c["target"],rival=c["rival"],feature=c["feature"],score_margin=c["pre_margin"],native_gain=c["gain"])
        p=b.prepare(credit,expected=prior.sha)
        assert b.snapshot()==prior
        s=b.commit(p,expected=prior.sha)
        tau_exact+=p.tau==c["tau"];clipped+=p.clipped
        exact+=sha256(s.dense(8).tobytes()).hexdigest()==c["bank_sha"]
        maxnorm=max(maxnorm,abs(s.norm2**.5-c["norm_after"]))
    elapsed=time.perf_counter()-started
    final=b.snapshot()
    return dict(seed=obj["seed"],receipt_sha=sha256(raw).hexdigest(),updates=len(rows),same_tau=tau_exact,exact_dense_bank=exact,
                clips=clipped,maximum_norm_delta=maxnorm,support=len(final.cols),dense_array_bytes=8*50257*4,
                packed_array_bytes=len(final.cols)*(8*4+8),audit_elapsed_s=elapsed,
                final_dense_sha=sha256(final.dense(8).tobytes()).hexdigest(),expected_final_sha=r["local_w"])
if __name__=="__main__":
    print(json.dumps([replay(p)for p in sys.argv[1:]],sort_keys=True,indent=2))

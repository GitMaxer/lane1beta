"""Fresh prospective fixed drift-control diagnostic after the inactive model.

No new fit, no changes to prior admission. Compare a deterministic compiled
shape policy, the same policy with the fixed two-poor-receipt fallback guard,
per-query shape, and previously gate-selected static defaults, on new
workload-owner seeds and shifts. Drift alarm sees actual issued receipts,
not independent oracle quality.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from hashlib import sha256

try:
    from . import benchmark_amortized_routing as a
except ImportError:
    import benchmark_amortized_routing as a


SEEDS=(114003,114017,114023,114037)
REGIMES=(("functional_buckets","duplicate_bridge"),("typed_joins","skew_components"),
         ("source_skew","dense_conflict"),("nonfunctional_shared","conflict_chain"))
# Frozen prior independent gate choices, not selected on this control.
FALLBACK={"incumbent":"plain","maximum":"core_color","certificate":"root"}


def run(h):
    episodes=a.episodes(h,SEEDS,REGIMES)
    result={}
    for objective,anchor in FALLBACK.items():
        runs={
            "fixed_gate_anchor":[a.run_episode(e,objective,anchor)for e in episodes],
            "per_query_shape":[a.run_episode(e,objective,"shape",anchor=anchor)for e in episodes],
            "compiled_shape":[a.run_episode(e,objective,"compiled_shape",anchor=anchor)for e in episodes],
            "compiled_shape_drift":[a.run_episode(e,objective,"compiled_shape",anchor=anchor,drift=True)for e in episodes],
        }
        result[objective]={"summary":{p:a.summary(r)for p,r in runs.items()},
                           "by_shift":{p:{shift:a.summary([r for r in rows if r["shift"]==shift])for shift in a.SHIFT}for p,rows in runs.items()}}
    return {"hkb_sha256":a.cq.PIN,"actual_clique_source_sha256":a.cq.pins(),
            "amortized_source_sha256":sha256(Path(a.__file__).read_bytes()).hexdigest(),
            "control_source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol":{"fresh_seeds":SEEDS,"regime_generators":REGIMES,"episodes":len(episodes),
                         "queries":len(episodes)*a.EP_LEN,"frozen_prior_gate_anchors":FALLBACK,
                         "no_fit_or_gate_change":True},
            "results":result}


if __name__=="__main__":
    print(json.dumps(run(a.cq.load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))

"""Optional replay against a sibling HKB module. No dependency for HMCE users."""

import json

import numpy as np

from .router import hkb_query
from .zone_probe import CASES, SEEDS, _panel


def replay(contract):
    count = 0
    worst = 0.0
    for seed in SEEDS:
        for case in CASES:
            _, held = _panel(seed, case)
            for _, z, cue, partial in held:
                wire = hkb_query(
                    z,
                    cue,
                    scope="test",
                    context="local",
                    time=count,
                    provenance="p",
                    uncertain=partial,
                    orientations=(("give", "agent", "alice", "patient", 0.8),),
                )
                query = contract.Query.parse(wire)
                if contract.Query.parse(query.wire()) != query:
                    raise ValueError("non-idempotent HKB query")
                np.testing.assert_array_equal(query.cue64, cue)
                np.testing.assert_array_equal(query.hmce_gain64, np.abs(cue))
                a, b = contract.as_micro(query.micro), z.microfield()
                np.testing.assert_array_equal(a.known, b.known)
                np.testing.assert_allclose(a.points, b.points, atol=1e-14, rtol=0)
                worst = max(worst, float(np.max(np.abs(a.points - b.points))))
                count += 1
    return {"queries": count, "max_point_error": worst}


if __name__ == "__main__":
    from ..hkb import contract

    print(json.dumps(replay(contract), sort_keys=True))

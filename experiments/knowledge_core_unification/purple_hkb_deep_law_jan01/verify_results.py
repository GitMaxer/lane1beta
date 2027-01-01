"""Audit all raw held/source/exception panels after model admission."""
from pathlib import Path
import json
if __name__=="__main__":
    xs=[json.loads(line) for line in (Path(__file__).parent/"results_final.jsonl").read_text().splitlines()if line]
    assert len(xs)==3
    for x in xs:
        assert x["initial"]["metadata"]["chains"]==256 and x["initial"]["metadata"]["source_receipts"]==1536
        assert x["metadata"]["chains"]==608 and x["metadata"]["source_receipts"]==3648
        assert x["chosen"]=={"8":"tt","17":"rule"}
        for f in ("8","17"):
            assert x["actual"][f]["statuses"]=={"hypothesis":192}
            assert x["actual"][f]["near_exact"]==192 and x["actual"][f]["no_action"]
        for f in ("27","35"):
            assert x["actual"][f]["statuses"]=={"no_qualified_law":192}
            assert x["actual"][f]["no_action"]
        assert x["width_paired"]==48 and x["exceptions"]["protected_unrelated"]==1 and x["exceptions"]["law_current"]
        assert all(r.get("work",0)<=30_000_000 for r in x["reports"].values())
        assert all(r.get("model_heap",0)<=4096 and r.get("model_wire",0)<=4096 for r in x["reports"].values()if r["admitted"])
    assert xs[0]["revocation"]["old_law_stale"]=="stale_law" and xs[0]["revocation"]["metadata"]["chains"]==607
    print("Exact held TT hypotheses:",sum(x["actual"]["8"]["near_exact"]for x in xs))
    print("Exact held structured-rule hypotheses:",sum(x["actual"]["17"]["near_exact"]for x in xs))
    print("Unstructured/arbitrary refusals:",sum(x["actual"][f]["statuses"]["no_qualified_law"]for x in xs for f in ("27","35")))
    print("Paired 256D/512D hypotheses:",sum(x["width_paired"]for x in xs))

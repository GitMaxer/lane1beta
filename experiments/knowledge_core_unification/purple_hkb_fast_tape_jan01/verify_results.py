"""Reconcile actual source/fit/cal/held and local capability outcomes."""
from pathlib import Path
import json
if __name__=="__main__":
    xs=[json.loads(l)for l in (Path(__file__).parent/"results_final.jsonl").read_text().splitlines()if l]
    assert len(xs)==2
    for x in xs:
        assert x["initial"]["check"]["chains"]==256 and x["initial"]["check"]["receipts"]==1536
        assert len(x["append"])==36 and sum(r["metrics"]["writes"]for r in x["append"])==2112
        assert x["append"][-1]["check"]["chains"]==608 and x["append"][-1]["check"]["receipts"]==3648
        assert len(x["local"])==9 and x["leak_rollback"]["exact"]
        local={s["label"]:s for s in x["local"]}
        assert local["unrelated true source acquisition"]["law_identity_preserved"]==[8,17]
        assert local["extra feature8-only qualified chain"]["law_identity_preserved"]==[17]
        assert local["revoke feature8 extra support (ABA roots)"]["aba_old_stale"]
        corr=local["feature8 semantic correction same receipts cohort"]
        assert corr["metrics"]["semantic_features_changed"]==[8] and corr["metrics"]["provenance_features_changed"]==[8,17,27]
        assert corr["same_spec_rebound"]==[17] and corr["refit_required"]==[8]
        assert local["wide revoke 24 target chains"]["metrics"]["tape_affected_targets"]==24
        assert local["wide reacquire 24 target chains"]["same_spec_rebound"]==[8,17]
        assert x["held"]["actual"]["8"]["near_exact"]==192 and x["held"]["actual"]["17"]["near_exact"]==192
        assert all(x["held"]["actual"][f]["statuses"]=={"no_qualified_law":192}for f in ("27","35"))
        assert x["exceptions"]["protected_unrelated"]==1 and x["exceptions"]["law_current"]
        assert x["final"]["chosen"]["8"]["current"] and x["final"]["chosen"]["17"]["current"]
    batch=sum(len(x["append"])+len(x["local"])for x in xs)
    print("Exact full-source compared batches:",batch)
    print("Authenticated source mutations:",sum(s["metrics"]["writes"]for x in xs for s in x["append"]+x["local"]))
    print("Exact held higher-order / rule hypotheses:",sum(x["held"]["actual"]["8"]["near_exact"]for x in xs),sum(x["held"]["actual"]["17"]["near_exact"]for x in xs))

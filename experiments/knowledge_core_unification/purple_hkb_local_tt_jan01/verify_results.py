"""Reconcile local, random and global actual-source drift result panels."""
import json
from pathlib import Path
if __name__=="__main__":
    path=Path(__file__).parent
    xs=[json.loads(l)for l in (path/"results_final.jsonl").read_text().splitlines()if l]
    assert len(xs)==4
    for x in xs:
        assert x["status"]=="complete" and x["block"]["outside_receipts_exact"] and x["block"]["rule_identity_retained"]
        selected=x["selected"];methods=x["methods"];m=methods[selected]
        assert m["admitted"] and m["retention_gate"] and m["outside_exact"]==m["outside"]["n"]
        assert m["protected_source_fit"]+x["block"]["detected"]["changed_fit"]==480
        assert m["model_heap"]<=4096 and m["work"]<=30_000_000
        assert x["restore"]["old_stale"] and x["restore"]["same_spec"] and x["restore"]["rule_exact_identity"]
        assert x["exception"]["acquired"]=="observed_fact" and x["exception"]["no_action"]
        assert x["held_actual"]["negative"]["statuses"]=={"no_qualified_law":384}
        if x["regime"]=="random":
            assert selected=="scope-abstain" and x["held_actual"]["inside"]["statuses"]=={"law_outside_domain":55}
        else:
            assert selected=="local-slice" and x["held_actual"]["inside"]["near_exact"]==x["held_actual"]["inside"]["statuses"]["hypothesis"]
            assert x["held_actual"]["outside"]["near_exact"]==x["held_actual"]["outside"]["statuses"]["hypothesis"]
        assert x["after_revoke"]["selected"]==selected
    global_result=json.loads((path/"results_global.json").read_text())
    assert global_result["detected"]=="no localized fit drift domain"and global_result["held_near_exact"]==192
    assert all(v["admitted"]for v in global_result["methods"].values())
    print("Local exact held hypotheses:",sum(x["held_actual"]["inside"]["near_exact"]+x["held_actual"]["outside"]["near_exact"]for x in xs))
    print("Random drift inside refusal:",xs[-1]["held_actual"]["inside"]["statuses"])
    print("Unrelated rule exact held:",sum(x["held_actual"]["rule"]["near_exact"]for x in xs))
    print("Global full refit exact held:",global_result["held_near_exact"])

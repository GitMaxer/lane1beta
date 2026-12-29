"""Recompute held input coordination/exclusion status and actual role indices."""
import collections,json
from pathlib import Path
base=Path(__file__).resolve().parent
def verify(path):
    d=json.loads(path.read_text())
    if not d["input_only"] or d["release_permitted"] or d["answer_used"] or d["B_filler_used"] or d["heldout_used"]:
        raise ValueError("unqualified input contrast")
    for cohort,v in d["summary"].items():
        g=[x for x in d["rows"] if x["cohort"]==cohort]
        correct=(lambda x:x["coordination"]["status"]==cohort and x["expected_roles"] in [list(v) for v in x["coordination"][cohort+"_pairs"]]) if cohort in ("ambiguous","exclusion") else lambda x:x["coordination"]["status"] not in ("ambiguous","exclusion")
        if v!=dict(total=len(g),baseline_unique=sum(x["baseline_pos"] is not None for x in g),coordination_correct=sum(correct(x) for x in g),
           false_ambiguity=sum(x["coordination"]["status"]=="ambiguous" for x in g) if cohort!="ambiguous" else 0,
           statuses=dict(collections.Counter(x["coordination"]["status"] for x in g))):
            raise ValueError("aggregate mismatch")
    return d["summary"]
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))

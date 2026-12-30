"""Independent closed numeric-plan cache validation and archived result checks."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from full_bank import unpack
from scorer import Plan
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
bank=root.parent/"y51"/"evidence"
refs={r["raw"]:r for r in json.load((bank/"summary.json").open())}
results=json.load((root/"results.json").open());subsets={r["raw"]:r for r in json.load((root/"subset.json").open())}
out=[]
for r in results:
    ref=refs[r["raw"]];blob=(bank/ref["output"]).read_bytes();assert hashlib.sha256(blob).hexdigest()==ref["payload_sha256"]
    rows,A,U,d=unpack(blob);assert d==ref["final_native_bank_digest"]==r["actual_bank_digest"]
    p=Plan(torch.tensor(np.stack([v[1]for v in rows])),torch.tensor(np.stack([v[2]for v in rows])),torch.tensor(A),torch.tensor(U))
    assert p.validate_closed_batch(d)
    c=r["scores"]["dense_cache"];assert c["n"]==2*len(rows)and c["all_scores_exact"]==c["raw_scores_exact"]==c["decision_exact"]==c["sdr_masks_exact"]==c["n"]and c["max_abs_error"]==0.
    z=subsets[r["raw"]];assert z["actual_bank_digest"]==d and all(v["full_scores_top_exact"]==v["n"]==len(rows)and v["max_abs_error"]==0 for v in z["subsets"].values())
    out.append(dict(raw=r["raw"],actual_bank_digest=d,exact_snapshot=True,full_queries=c["n"],subset_queries=sum(v["n"]for v in z["subsets"].values())))
with (root/"audit.json").open("x")as f:json.dump(dict(status="INDEPENDENT_Y52_CLOSED_NUMERIC_PLAN_PASS",rows=out,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")

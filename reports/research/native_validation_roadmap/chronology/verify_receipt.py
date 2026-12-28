"""Light offline receipt verification; does not instantiate the organism."""
import argparse, gzip, hashlib, json
from pathlib import Path
import numpy as np
from source_chronology import Row,source_lift,state_differences,describe

def verify(path):
    j=json.load(gzip.open(path,"rt"))
    assert j["source_commit"]=="4aa429014f4a06ddc96b5140081389e98d477b6b"
    assert j["total_physical_ticks"]==sum(a["physical_ticks"] for a in j["arms"].values())==21
    ps={}
    for name,a in j["arms"].items():
        assert a["rollback_exact"]
        for key in ("input","router","ca3","mesh"):
            rows=[Row(r["tick"],key,r[key]) for r in a["rows"]]
            cov=[(r.tick,True) for r in rows];width=len(rows[0].vector)
            q=(state_differences if key in ("ca3","mesh") else source_lift)(rows,cov,width)
            assert describe(q)==a["paths"][key],(name,key)
            if key=="input":ps[name]=q["whole"]
        q=a["query_read"]
        assert q["eventful"] and not q["committed"] and q["vocab_count"]==50257
        d=np.asarray(q["read"],dtype=np.float32)
        assert hashlib.sha256(d.tobytes()).hexdigest()==q["read_sha256"]
        assert q["raw_top5_token_ids"][0]==36883
        assert q["distribution_observed_frame_ticks"]==q["distribution_expected_ticks"]
    assert np.array_equal(ps["ordered"].total,ps["reverse"].total)
    epsilon=float(np.linalg.norm(ps["ordered"].area+ps["reverse"].area))
    assert epsilon<1e-12 and np.linalg.norm(ps["repeated_mean"].area)==0
    print("All 12 observed channel receipts replay exact; read SHA verified; actual reverse area sign L2 residual",epsilon)
    print("Full vocabulary logits only hash/metrics in receipt; not independently replayable from this artifact.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);verify(p.parse_args().receipt)


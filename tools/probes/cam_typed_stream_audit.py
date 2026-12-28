"""Audit typed streaming transport byte accounts and actual native parity."""
import argparse,json
from pathlib import Path
def receipts(arms):
    a,b=[arms[m] for m in ("generic","typed")]
    if "receipt" in a:a=a["receipt"];b=b["receipt"]
    assert a["exact"] and b["exact"];x,y=a["codec"],b["codec"]
    for k in ("base_sha256","target_sha256","base_bytes","target_bytes","records","chunk_size"):assert x[k]==y[k]
    assert y["archive_bytes"]<=x["archive_bytes"]
    assert not set(x["by_mode"])&{"6","7"}
    for c in (x,y):
        assert sum(r["logical_bytes"] for r in c["by_mode"].values())==c["target_bytes"]
        assert sum(r["records"] for r in c["by_mode"].values())==c["records"]
    return dict(generic_bytes=x["archive_bytes"],typed_bytes=y["archive_bytes"],typed_records=sum(y["by_mode"].get(m,{}).get("records",0) for m in ("6","7")),generic_encode=a["encode_seconds"],typed_encode=b["encode_seconds"])
def audit(data):
    rows=data["fixtures"];assert len({r["source_sha256"] for r in rows})==1;samples=[]
    for f in rows:
        a,b=[f["arms"][m] for m in ("generic","typed")]
        assert f["initial_restored"] and a["native"]==b["native"] and a["validation"]==b["validation"] and a["runtime_sha256"]==b["runtime_sha256"]
        assert f["base_attested_members"]>0 and f["target_attested_members"]>0
        samples.append(dict(seed=f["seed"],training_ticks=sum(t["physical_ticks"] for t in f["training"]),matched_native_ticks=len(a["native"]["physical"]),
             base_attested_members=f["base_attested_members"],target_attested_members=f["target_attested_members"],attestation_seconds=f["attestation_seconds"],**receipts(f["arms"])))
    standalone=receipts(data["large_generic"]["arms"]) if data["large_generic"] is not None else None
    return dict(status="AUDITED_NATIVE_EXACT_TYPED_ORDERED_STREAM_DELTA",source_sha256=rows[0]["source_sha256"],samples=samples,generic=standalone,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

"""Independent native source receipts and bounded decode-lifetime audit."""
import argparse,json
from pathlib import Path

def audit(fixtures):
    samples=[]
    for f in fixtures:
        assert f["initial_restored"]
        assert all(p in f["normalization_paths"] for p in f["actual_differing_paths"])
        assert all(p==["protected_witness","observed_language_records"] for p in f["quiet_differing_paths"])
        a,b=[f["arms"][m] for m in ("eager","lazy")]
        assert a["normalized_post_sha256"]==b["normalized_post_sha256"]
        for key in ("credit_receipts","physical_receipts","query_receipts","physical_ticks"):
            assert a["training"][key]==b["training"][key]
        assert a["training"]["physical_ticks"]==f["actual_native_training_pilot"]["physical_ticks"]
        for path in f["normalization_paths"]:
            stamp=len(path)==4 and path[:2]==["core","language_memory_records"] and type(path[2]) is int and path[3]=="observed_at"
            identity=len(path)==7 and path[:4]==["core","_apical_episode_cache","memory_stamp","items"] and type(path[4]) is int and path[5]=="items" and path[6] in (1,2,5)
            assert stamp or identity
        qa,qb=[x["evaluation"]["settled"] for x in (a,b)]
        assert {k:v for k,v in qa.items() if k!="protected_witness"}=={k:v for k,v in qb.items() if k!="protected_witness"}
        assert {k:v for k,v in qa["protected_witness"].items() if k!="observed_language_records"}=={k:v for k,v in qb["protected_witness"].items() if k!="observed_language_records"}
        assert a["evaluation"]["results"]==b["evaluation"]["results"]
        assert a["evaluation"]["physical_ticks"]==b["evaluation"]["physical_ticks"]
        assert all(x["evaluation"]["settled"]["protected_owners_unchanged"] for x in (a,b))
        assert len(a["rows"])==len(b["rows"])
        mem={}
        for name,arm in (("eager",a),("lazy",b)):
            rows=arm["rows"];m=arm["memory"]
            assert len({r["tick"] for r in rows})==len(rows)
            assert m["mode"]==name
            assert m["decoded_pairs"]==sum(r["consumed"] for r in rows)
            assert all(r["decode_exact"] and r["sources_released"] for r in rows if r["consumed"])
            if name=="eager":assert m["authorized_pairs"]==m["decoded_pairs"]
            else:
                assert m["authorized_pairs"]==sum(bool(r.get("lazy_authorized")) for r in rows)
                assert m["authorized_but_not_decoded"]==m["authorized_pairs"]-m["decoded_pairs"]
                assert all(r["lazy_authorized"] for r in rows if r["consumed"])
                assert m["peak_live_decoded_tensors"]<=2
                assert m["peak_live_decoded_bytes"]<=max((r["zonal_bytes"]+r["recurrent_bytes"] for r in rows),default=0)
            assert m["live_decoded_bytes_at_exit"]==0
            mem[name]=m
        for ar,br in zip(a["rows"],b["rows"]):
            mutable={"consumed","decode_exact","lazy_authorized","sources_released"}
            assert {k:v for k,v in ar.items() if k not in mutable}=={k:v for k,v in br.items() if k not in mutable}
            assert not br["consumed"] or ar["consumed"]
        samples.append(dict(seed=f["seed"],captured_pairs=len(a["rows"]),memory=mem,
           training_ticks=a["training"]["physical_ticks"],evaluation_ticks=a["evaluation"]["physical_ticks"],
           normalized_state=a["normalized_post_sha256"]))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_EXACT_LAZY_ELIGIBILITY",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()

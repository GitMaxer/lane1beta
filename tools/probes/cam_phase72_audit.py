"""Audit exact native sparse/ordinary proposal and downstream state parity."""
import argparse,json
from pathlib import Path
def audit(fixtures):
    samples=[]
    for f in fixtures:
        a,b,p=[f["arms"][m] for m in ("observe","sparse","plain")]
        assert f["initial_restored"] and a["normalized_post_sha256"]==b["normalized_post_sha256"]==p["normalized_post_sha256"]
        assert all(x in f["normalization_paths"] for x in f["actual_differing_paths"]+f["plain_differing_paths"])
        for path in f["normalization_paths"]:
            stamp=len(path)==4 and path[:2]==["core","language_memory_records"] and type(path[2]) is int and path[3]=="observed_at"
            identity=len(path)==7 and path[:4]==["core","_apical_episode_cache","memory_stamp","items"] and type(path[4]) is int and path[5]=="items" and path[6] in (1,2,5)
            assert stamp or identity
        assert all(x==["protected_witness","observed_language_records"] for x in f["quiet_differing_paths"])
        assert a["training"]==b["training"]==p["training"]
        assert a["evaluation"]["results"]==b["evaluation"]["results"]==p["evaluation"]["results"] and a["evaluation"]["physical_ticks"]==b["evaluation"]["physical_ticks"]==p["evaluation"]["physical_ticks"]
        assert a["evaluation"]["settled"]["protected_owners_unchanged"] and b["evaluation"]["settled"]["protected_owners_unchanged"]
        assert len(a["wall_learn_ns"])==len(b["wall_learn_ns"])==len(p["wall_learn_ns"])
        n=nc=m=0
        for ar,br in zip(a["rows"],b["rows"],strict=True):
            assert {k:v for k,v in ar.items() if k!="elapsed_ns"}=={k:v for k,v in br.items() if k!="elapsed_ns"}
            assert ar["tick_ids"]==[x["tick"] for x in ar["rows"]] and all(i<j for i,j in zip(ar["tick_ids"],ar["tick_ids"][1:]))
            for r in ar["rows"]:
                assert 0<=r["zonal_nonzero"]<=r["zonal_edges"] and 0<=r["recurrent_nonzero"]<=r["recurrent_edges"]
                n+=r["zonal_edges"]+r["recurrent_edges"];nc+=r["zonal_nonzero"]+r["recurrent_nonzero"];m+=1
        samples.append(dict(seed=f["seed"],scaled=f["scaled"],calls=len(a["rows"]),ticks=m,edges=n,nonzero=nc,
            observe_ns=sum(x["elapsed_ns"] for x in a["rows"]),sparse_ns=sum(x["elapsed_ns"] for x in b["rows"]),wall_plain_ns=sum(p["wall_learn_ns"]),wall_observe_ns=sum(a["wall_learn_ns"]),wall_sparse_ns=sum(b["wall_learn_ns"]),order=f["order"]))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_EXACT_SUPPORT_SPARSE_MESH",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

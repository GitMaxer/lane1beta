"""Audit combined native archive/episode/history carrier physical parity."""
import argparse,json
from pathlib import Path
def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    total=dict(actual_records=0,actual_matched_life_ticks=0,actual_graph_reads=0,actual_native_replay_updates=0,
        actual_isolated_swr_calls=0)
    by_load={}
    for r in rows:
        dense=r["arms"]["dense"];sizes=r["sizes"];delta=r["delta"];assert r["reconstructed_archive_exact"]
        assert delta["target_bytes"]==sizes["combined"] and delta["base_bytes"]==sizes["reference"] and delta["archive_bytes"]==sizes["delta"]
        assert delta["header_bytes"]+delta["body_bytes"]==sizes["delta"]
        assert sum(x["logical_bytes"] for x in delta["by_mode"].values())==sizes["combined"]
        if delta["format"]=="v1":assert sum(x["encoded_bytes"] for x in delta["by_mode"].values())==delta["body_bytes"]
        else:assert delta["format"]=="v2" and sum(x["transformed_bytes"] for x in delta["by_mode"].values())<=sizes["combined"]
        bank=r["pack"];frame=r["arms"]["combined_runtime_frames"]["storage"]
        assert bank["logical_sha256"]==r["bank_sha256"] and bank["storage_format"]=="uint8" and bank["protected_exact"]
        assert bank["released_feature_tensors"]==bank["records"] and bank["packed_accounted_bytes"]<bank["dense_accounted_bytes"]
        assert frame["exact_sha256"]==r["episode_sha256"] and frame["records"]==r["load"] and frame["dense_tensor_objects_still_live"]==0
        assert frame["packed_tree_accounted_bytes"]<frame["dense_tree_accounted_bytes"]
        native_storage=dict(historical_records=bank["records"],history_dense_accounted=bank["dense_accounted_bytes"],
            history_packed_accounted=bank["packed_accounted_bytes"],runtime_episode_tensor_objects_released=frame["tensor_objects"],
            episode_dense_accounted=frame["dense_tree_accounted_bytes"],episode_packed_accounted=frame["packed_tree_accounted_bytes"])
        for k,v in native_storage.items():total[k]=total.get(k,0)+v
        for m,a in r["arms"].items():
            assert all(a[k]==dense[k] for k in ("native","replay","normalized_after","validation"))
            assert a["replay"]["actual_projector_updates"]==16 and a["replay"]["physical_ticks"]==0 and a["replay"]["protected_exact"]
            assert len(a["native"]["physical"])==48 and len(a["native"]["graph"])==r["load"]
            total["actual_matched_life_ticks"]+=len(a["native"]["physical"]);total["actual_graph_reads"]+=len(a["native"]["graph"])
            total["actual_native_replay_updates"]+=16;total["actual_isolated_swr_calls"]+=1
        total["actual_records"]+=r["load"]
        assert sizes["reference_zlib_plus_delta"]==sizes["reference_zlib"]+sizes["delta"]
        assert sizes["independent_zlib_pair"]==sizes["reference_zlib"]+sizes["combined_zlib"]
        for k,v in sizes.items():total[k+"_bytes"]=total.get(k+"_bytes",0)+v
        g=by_load.setdefault(str(r["load"]),{k:0 for k in sizes})
        for k,v in sizes.items():g[k]+=v
    return dict(status="AUDITED_NATIVE_EXACT_COMBINED_STORAGE",source_sha256=rows[0]["source_sha256"],totals=total,by_load=by_load,
        G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

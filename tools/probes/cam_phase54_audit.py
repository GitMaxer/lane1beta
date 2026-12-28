"""Audit exact native full-checkpoint trajectory archives and physical restore."""
import argparse,json
from pathlib import Path

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    total=dict(native_full_bytes=0,independent_zlib_bytes=0,chain_bytes=0,fixed_base_bytes=0,chain_compressed_base_bytes=0,fixed_compressed_base_bytes=0,
        actual_matched_physical_ticks=0,native_graph_reads=0,isolated_swr_calls=0,rejected=0,actual_training_ticks=0,base_warmup_ticks=0,v1_chain_bytes=0,independent_plane_chain_bytes=0,reference_copy_logical_bytes=0)
    samples=[]
    for r in rows:
        dense=r["native_file_bytes"];sha=r["native_file_sha256"];zlib=r["independent_zlib_bytes"]
        assert r["compressed_base_verified"] and r["all_independent_zlib_exact"]
        assert len(dense)==len(sha)==len(zlib)==3 and len(r["results"])==2 and all(x>0 for x in dense)
        chain=fixed=dense[0];sample={}
        for i,v in enumerate(r["results"],1):
            assert v["index"]==i and v["exact_file"] and v["exclusive_write_verified"] and v["ordinary"]==v["restored"]
            for method,b,candidates in ((v["chain"],i-1,v["chain_candidates"]),(v["fixed_base"],0,v["fixed_candidates"])):
                assert method["base_sha256"]==sha[b] and method["target_sha256"]==sha[i]
                assert method["base_bytes"]==dense[b] and method["target_bytes"]==dense[i]
                assert sum(x["logical_bytes"] for x in method["by_mode"].values())==dense[i]
                assert method["header_bytes"]+method["body_bytes"]==method["archive_bytes"]
                assert min(candidates.values())==method["archive_bytes"] and set(candidates)=={"v1_segmented","selected","xor_all","selected_planes","independent_planes","independent"}
                if method["format"]=="v1":assert sum(x["encoded_bytes"] for x in method["by_mode"].values())==method["body_bytes"]
                else:assert sum(x["transformed_bytes"] for x in method["by_mode"].values())<=dense[i]
                assert method["archive_bytes"]==candidates["v1_segmented" if method["format"]=="v1" else method["policy"]]
            chain+=v["chain"]["archive_bytes"];fixed+=v["fixed_base"]["archive_bytes"]
            total["v1_chain_bytes"]+=v["chain_candidates"]["v1_segmented"];total["independent_plane_chain_bytes"]+=v["chain_candidates"]["independent_planes"]
            total["reference_copy_logical_bytes"]+=v["chain"]["by_mode"].get("copy",{}).get("logical_bytes",0)
            native=v["ordinary"]["native"];assert len(native["physical"])==48 and native["swr"]["swr_gate_open"]
            total["actual_matched_physical_ticks"]+=2*len(native["physical"]);total["native_graph_reads"]+=2*len(native["graph"])
            total["isolated_swr_calls"]+=2;total["rejected"]+=len(v["rejected"])
            assert {x["label"] for x in v["rejected"]}=={"base","delta","target","trailing_outer_attested","header_extent_outer_attested","corrupt_segment_outer_attested"}
            sample[str(i)]=dict(dense=dense[i],independent_zlib=zlib[i],chain=v["chain"],fixed=v["fixed_base"])
        total["v1_chain_bytes"]+=dense[0];total["independent_plane_chain_bytes"]+=dense[0]
        total["native_full_bytes"]+=sum(dense);total["independent_zlib_bytes"]+=sum(zlib);total["chain_bytes"]+=chain;total["fixed_base_bytes"]+=fixed
        total["chain_compressed_base_bytes"]+=chain-dense[0]+zlib[0];total["fixed_compressed_base_bytes"]+=fixed-dense[0]+zlib[0]
        total["actual_training_ticks"]+=sum(x["physical_ticks"] for x in r["training"]);total["base_warmup_ticks"]+=r["warmup"]["physical_ticks"]
        samples.append(dict(seed=r["seed"],snapshots=sample,base_bytes=dense[0]))
    return dict(status="AUDITED_NATIVE_EXACT_FULL_CHECKPOINT_TRAJECTORY",source_sha256=rows[0]["source_sha256"],samples=samples,totals=total,
        chain_saving=1-total["chain_bytes"]/total["native_full_bytes"],fixed_saving=1-total["fixed_base_bytes"]/total["native_full_bytes"],
        independent_zlib_saving=1-total["independent_zlib_bytes"]/total["native_full_bytes"],
        chain_vs_independent_zlib_with_compressed_base=1-total["chain_compressed_base_bytes"]/total["independent_zlib_bytes"],
        fixed_vs_independent_zlib_with_compressed_base=1-total["fixed_compressed_base_bytes"]/total["independent_zlib_bytes"],G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in res.items() if k!="samples"},indent=2))
if __name__=="__main__":main()

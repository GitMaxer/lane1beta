"""Audit native and separately labeled generic streaming checkpoint receipts."""
import argparse,json
from pathlib import Path

def stream_receipt(rcp,target,neighbor):
    s=rcp["codec"]
    assert s["target_bytes"]==target and sum(v["logical_bytes"] for v in s["by_mode"].values())==target
    assert sum(v["records"] for v in s["by_mode"].values())==s["records"]
    assert s["archive_bytes"]==92+17*s["records"]+sum(v["payload_bytes"] for v in s["by_mode"].values())
    assert s["adjacent_refs"] is neighbor and s["target_sha256"]==rcp["restore"]["sha256"]

def memory_receipt(rcp):
    assert rcp["measurement"]=="fresh_lightweight_linux_ProcVmHWM"
    assert rcp["process_peak_rss_bytes"]>=rcp["process_peak_rss_before_bytes"]>=rcp["process_current_rss_before_bytes"]
    assert rcp["process_peak_rss_bytes"]>=rcp["process_current_rss_after_bytes"]
    assert rcp["encode_seconds"]>0 and rcp["decode_seconds"]>0

def audit(data):
    rows=data["fixtures"];assert len({r["source_sha256"] for r in rows})==1
    total=dict(actual_learning_ticks=0,actual_matched_life_ticks=0,actual_graph_reads=0,actual_isolated_swr_calls=0,
        native_target_bytes=0,stream_delta_bytes=0,neighbor_delta_bytes=0,bounded_delta_bytes=0,independent_zlib_bytes=0)
    for r in rows:
        a,b,n=r["arms"]["stream"],r["arms"]["bounded"],r["arms"]["neighbor"]
        assert all(a[k]==x[k] for x in (b,n) for k in ("native","runtime_sha256","validation"))
        s=a["receipt"]["codec"];t=b["receipt"]["codec"];u=n["receipt"]["codec"]
        assert len({x["receipt"]["codec"]["target_sha256"] for x in (a,b,n)})==1 and all(x["receipt"]["codec"]["target_sha256"]==x["receipt"]["restore"]["sha256"] for x in (a,b,n))
        assert s["target_bytes"]==t["target_bytes"]==u["target_bytes"]==r["target_bytes"]
        stream_receipt(a["receipt"],r["target_bytes"],False);stream_receipt(n["receipt"],r["target_bytes"],True)
        assert u["archive_bytes"]<=s["archive_bytes"] and set(r["benchmark_order"])=={"stream","neighbor","bounded"}
        for x in (a,b,n):memory_receipt(x["receipt"])
        total["native_target_bytes"]+=r["target_bytes"];total["stream_delta_bytes"]+=s["archive_bytes"];total["neighbor_delta_bytes"]+=u["archive_bytes"];total["bounded_delta_bytes"]+=t["archive_bytes"]
        total["independent_zlib_bytes"]+=r["independent_zlib_bytes"];total["actual_learning_ticks"]+=sum(x["physical_ticks"] for x in r["training"])
        total["actual_matched_life_ticks"]+=3*len(a["native"]["physical"]);total["actual_graph_reads"]+=3*len(a["native"]["graph"]);total["actual_isolated_swr_calls"]+=3
    large=data["large_generic"]
    if large is not None:
        assert large["label"]=="synthetic_generic_torch_storage_not_native_G3" and large["target_bytes"]>64*1024**2
        a,n=large["arms"]["stream"],large["arms"]["neighbor"]
        stream_receipt(a,large["target_bytes"],False);stream_receipt(n,large["target_bytes"],True)
        assert n["codec"]["archive_bytes"]<=a["codec"]["archive_bytes"] and a["codec"]["target_sha256"]==n["codec"]["target_sha256"]
        memory_receipt(a);memory_receipt(n)
    return dict(status="AUDITED_NATIVE_EXACT_STREAMING_CHECKPOINT",source_sha256=rows[0]["source_sha256"],totals=total,large_generic=large,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

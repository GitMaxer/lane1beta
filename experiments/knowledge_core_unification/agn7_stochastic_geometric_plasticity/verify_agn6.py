"""Independently recompute numerical AGN-6 aggregates from complete CI JSONs.
No native individual traces are published by this script.
"""
import argparse,json
from pathlib import Path

def verify(d):
    rows=d["rows"];modes=("plain","observe","portable_bg","portable_both","portable_restart")
    assert set(rows)==set(modes)
    n=len(rows["plain"])
    assert n==16 and d["actual_ticks"]==5*n and d["rollback_verified"]==5 and d["stochastic"]
    for m in modes:
        rr=rows[m]
        assert len(rr)==n and [x["tick"] for x in rr]==list(range(rr[0]["tick"],rr[0]["tick"]+n))
        assert [x["cue"] for x in rr]==[x["cue"] for x in rows["plain"]]
        for x in rr:
            if m!="plain":
                assert set(x["route"])=={z["zone"] for z in x["draws"]}
                assert len(x["draws"])==len(x["route"])
                assert all(z["ou_n"]>0 for z in x["draws"])
    def eq(a,b,k):return sum(x[k]==y[k] for x,y in zip(rows[a],rows[b],strict=True))
    for k in ("tick","cue","route","spikes","count","mesh","final"):
        assert eq("plain","observe",k)==n
        assert eq("portable_both","portable_restart",k)==n
    assert eq("portable_both","portable_restart","draws")==n
    maps=[{(x["tick"],z["zone"]):z for x in rows[m] for z in x["draws"]} for m in ("portable_bg","portable_both")]
    common=set(maps[0])&set(maps[1])
    assert common and all(maps[0][k]["background_uniform"]==maps[1][k]["background_uniform"] is not None for k in common)
    return dict(seed=d["seed"],columns=d["columns"],neurons=d["neurons"],actual_ticks=d["actual_ticks"],
        stock_exact=n,resume_exact=n,resume_draw_exact=n,background_common=len(common),
        portable_vs_native_spike_exact=eq("observe","portable_both","spikes"),
        portable_vs_native_mesh_exact=eq("observe","portable_both","mesh"),
        portable_vs_native_final_exact=eq("observe","portable_both","final"),
        rollbacks=d["rollback_verified"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=[verify(json.loads(x.read_text())) for x in a.files]
    out=dict(run_id=53239321690,rows=r,totals={k:sum(v[k] for v in r) for k in r[0] if k not in ("seed","columns","neurons")})
    a.output.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))

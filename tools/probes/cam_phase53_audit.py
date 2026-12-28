"""Independent actual wire decode/temporal residual and Mesh receipt audit."""
import argparse,json,math
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];totals={}
    for r in rows:
        sample={}
        for mode,a in r["arms"].items():
            t=a["training"];p=r["new_pilot"]
            assert t["physical_ticks"]==p["physical_ticks"]
            assert [v["frame_tick_ids"] for v in t["physical_receipts"]]==[v["frame_tick_ids"] for v in p["physical_receipts"]]
            all_ticks={i for v in t["physical_receipts"] for i in v["frame_tick_ids"]}
            s=dict(calls=0,actual_credit_ticks=0,dense_bytes=0,encoded_wire_bytes=0,raw_nonzero=0,used_nonzero=0,
                max_relative_cumulative_error=0.,dense_vs_used_weight_drift=0.,actual_native_update_norm=0.)
            used_ticks=set()
            for v in a["credit_rows"]:
                raw=torch.tensor(v["raw"],dtype=torch.float32);used=torch.tensor(v["used"],dtype=torch.float32)
                assert data_sha256(raw)==v["raw_sha256"] and data_sha256(used)==v["used_sha256"]
                assert all(i in all_ticks and i not in used_ticks for i in v["ticks"]);used_ticks.update(v["ticks"])
                assert len(raw)==len(v["ticks"]) and v["physical_ticks_added"]==0 and raw.shape==used.shape
                assert v["expected_used_sha256"]==v["actual_after_sha256"]
                scale=float(raw.abs().max());assert scale==v["scale"]
                wire=bytes.fromhex(v["wire_hex"]);codes=[(c>>i)&3 for c in wire for i in (0,2,4,6)]
                n=raw.numel();assert len(wire)==(n+3)//4 and not any(c==3 for c in codes[:n]) and not any(codes[n:])
                decoded=torch.tensor([0. if c==0 else scale if c==1 else -scale for c in codes[:n]],dtype=torch.float32).reshape_as(raw)
                assert not bool(((raw.abs().sum(1)==0)&(decoded.abs().sum(1)!=0)).any())
                if mode=="observe":assert torch.equal(used,raw) and v["dense_proposal_sha256"]==v["actual_after_sha256"]
                else:assert torch.equal(used,decoded)
                acc=torch.zeros(raw.shape[1],dtype=torch.float64);expected=[]
                for x in raw.double():
                    if not bool(x.any()) or scale==0:
                        expected.append(torch.zeros_like(x));continue
                    y=x+acc if mode=="feedback" else x
                    q=torch.sign(y)*(y.abs()>=scale*.5)
                    if mode=="feedback":acc=y-scale*q
                    expected.append(q*scale)
                assert torch.equal(torch.stack(expected).float(),decoded)
                cum=float((raw.double()-used.double()).cumsum(0).abs().max())
                assert cum==v["cumulative_error"] and v["dense_bytes"]==n*4 and v["wire_bytes"]==len(wire)+4
                if mode=="feedback":assert cum<=.5*scale+1e-12
                s["calls"]+=1;s["actual_credit_ticks"]+=len(v["ticks"]);s["dense_bytes"]+=v["dense_bytes"];s["encoded_wire_bytes"]+=v["wire_bytes"]
                s["raw_nonzero"]+=v["raw_nonzero"];s["used_nonzero"]+=v["used_nonzero"]
                s["max_relative_cumulative_error"]=max(s["max_relative_cumulative_error"],cum/scale if scale else 0.)
                s["dense_vs_used_weight_drift"]+=v["dense_vs_used_weight_drift"];s["actual_native_update_norm"]+=v["native_update_norm"]
            s["language"]=counts(a["evaluation"]);sample[mode]=s
            agg=totals.setdefault(mode,{k:0 for k in s if k!="language"})
            for k,value in s.items():
                if k=="language":continue
                if k=="max_relative_cumulative_error":agg[k]=max(agg[k],value)
                else:agg[k]+=value
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_TIME_RESOLVED_TERNARY_MESH",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res["totals"],indent=2))
if __name__=="__main__":main()

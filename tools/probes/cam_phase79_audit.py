"""Independent native actual representation source and rounded trust audit."""
import argparse,json,math
from pathlib import Path
import torch
from tools.probes.cam_phase61_audit import tensor_receipt
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def spectrum(W):
    """Offline descriptive encoder singular spectrum, not NTK/Jacobian rank."""
    sv=torch.linalg.svdvals(W.double())
    mass=sv.square()
    total=float(mass.sum())
    if not total:return dict(stable_rank=0.,effective_energy_rank=0.,relative_min=0.)
    prob=mass/mass.sum();positive=prob[prob>0]
    return dict(stable_rank=total/float(mass.max()),effective_energy_rank=float(torch.exp(-(positive*positive.log()).sum())),
                relative_min=float(sv[-1]/sv[0]))

def audit(fixtures):
    samples=[]
    for f in fixtures:
        assert f["initial_restored"] and f["geometry"]=={"columns":4,"neurons_per_column":256,"top_k":2}
        modes={}
        base=f["arms"]["native"]["start_hashes"]
        for mode,a in f["arms"].items():
            t=a["training"];pilot=f["new_pilot"];assert t["physical_ticks"]==pilot["physical_ticks"]
            assert [r["frame_tick_ids"] for r in t["physical_receipts"]]==[r["frame_tick_ids"] for r in pilot["physical_receipts"]]
            assert a["start_hashes"]==base
            if mode=="freeze":
                assert t["representation"] is None
                for k in ("temporal","mesh_encoder"):assert a["end_hashes"][k]==base[k] and a["actual_weight_changes"][k]==0.
                assert "native" in modes
                frozen={k:dict(before=v["before"],after=v["before"]) for k,v in modes["native"]["encoder_spectrum"].items()}
                modes[mode]=dict(steps=0,limited=0,language=counts(a["evaluation"]),changes=a["actual_weight_changes"],encoder_spectrum=frozen);continue
            s=t["representation"];W={k:tensor_receipt(v) for k,v in s["start_W"].items()};initial={k:v.clone() for k,v in W.items()}
            source={(r["pair_index"],r["position"]):r for r in t["credit_receipts"] if r["updated"]};visited=set();limited=0;cap_ratios=[]
            for row in s["rows"]:
                kind=row["kind"];key=(row["pair_index"],row["position"]);g=source[key]
                assert (key,kind) not in visited and g["native_event"] and g["error_observed"] and g["raw_logits_sha256"]==row["native_logits_sha256"] and g["physical_tick_ids"][-1]==row["tick"]
                visited.add((key,kind));left=tensor_receipt(row["left"]);right=tensor_receipt(row["right"]);u=left.T@right
                if row["binding"] is not None:u.add_(tensor_receipt(row["binding"]))
                u/=float(row["denominator"]);assert data_sha256(u)==row["update_sha256"] and data_sha256(W[kind])==row["before_sha256"]
                gain=row["native_gain"];cap=s["tau"]*float(W[kind].double().norm());request=gain*float(u.double().norm())
                scale=1. if mode=="native" else .5 if mode=="half" else min(1.,cap/request) if request>0 else 1.
                assert math.isclose(cap,row["cap"],abs_tol=1e-12) and math.isclose(request,row["request_norm"],abs_tol=1e-12)
                assert math.isclose(scale,row["nominal_scale"],abs_tol=1e-12)
                before=W[kind]
                for attempt in range(13):
                    v=before.clone().add_(u,alpha=gain*scale).clamp_(-2.,2.);norm=float((v.double()-before.double()).norm())
                    if mode!="trust" or norm<=cap:break
                    scale=scale*(.999 if attempt==0 else .5) if attempt<11 else 0.
                else:raise AssertionError("Native trust cap failed")
                assert attempt==row["backtracks"] and math.isclose(scale,row["actual_scale"],abs_tol=1e-12)
                assert norm==row["applied_norm"] and data_sha256(v)==row["after_sha256"]
                W[kind]=v;limited+=scale<1
                if cap:cap_ratios.append(norm/cap)
            assert visited=={(k,n) for k in source for n in W}
            for k,n in (("temporal_encoder","temporal"),("mesh_vector_encoder","mesh_encoder")):
                assert data_sha256(W[k])==s["end_sha256"][k]==a["end_hashes"][n]
                assert float((W[k]-initial[k]).norm())==a["actual_weight_changes"][n]
            modes[mode]=dict(steps=len(s["rows"]),limited=limited,max_cap_ratio=max(cap_ratios,default=0.),language=counts(a["evaluation"]),changes=a["actual_weight_changes"],
                             encoder_spectrum={k:dict(before=spectrum(initial[k]),after=spectrum(W[k])) for k in W})
        samples.append(dict(seed=f["seed"],arms=modes))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_EXACT_REPRESENTATION_TRUST",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

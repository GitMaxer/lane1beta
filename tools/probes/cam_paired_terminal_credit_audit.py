"""Independent audit of actual bounded pair-gradient and terminal history."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import torch
from tools.probes.cam_position_projector_credit_audit import audit as common_audit,training_audit as native_audit,margin_summary,outcomes
from ziwago.organism.trainer_handoff import data_sha256

MODES=("projector_native","projector_terminal_guard","projector_paired_guard")
TOL=2e-6

def _margin(x,W,eos):
    z=x@W
    return float(z[eos]-max(z[i] for i in range(len(z)) if i!=eos))

def _gap(x,W,y,eos):
    z=x@W
    return float(z[y]-z[eos])

def compare_scalar(a,b,eps):
    assert (a is None)==(b is None)
    if a is not None:assert math.isclose(a,b,abs_tol=eps,rel_tol=1e-7),(a,b)

def checker(f,t,mode,*,portable=False):
    if mode=="projector_native":baseline=native_audit(f,t,mode,portable=portable)
    else:baseline=None
    W=torch.tensor(f["initial_projector"],dtype=torch.float32);v=f["vocab"];eos=v.index(f["eos_id"])
    rows=t["physical"];p=f["pilot"]["physical"]
    assert len(rows)==len(p)==80 and t["ticks"]==f["pilot"]["ticks"] and len(t["chronology"])==len(t["queries"])==40
    history=[];first=None;pair_gains=[];natural_terminal=0;blocked=0;scaled=0;projected=0;projected_nonzero=0;counterfactual_pair_losses=0;floor_checks=0;min_slack=None
    exact=True;actual_hash=data_sha256(W);first_changed=None
    norms={k:dict(updates=0,raw=0.,native=0.,applied=0.,gain=0.) for k in ("content","EOS")}
    eps=2e-5 if portable else 2e-6
    for i,(r,b) in enumerate(zip(rows,p,strict=True)):
        assert r["index"]==i and r["position"]==i%2 and r["target_token_id"]==b["target_token_id"]
        target=v.index(r["target_token_id"]);is_eos=target==eos
        assert r["target_is_eos"] is is_eos==(i%2==1)
        assert r["frame_tick_ids"]==b["frame_tick_ids"] and r["window_ticks"]==b["window_ticks"]
        assert r["tick_before"]==b["tick_before"] and r["tick_after"]==b["tick_after"]
        assert r["learning_observed"] and not r["recovery_credit_held"] and r["updated"] is r["any_eventful"]
        assert r["effective_credit_gain"]==r["requested_credit_gain"]
        if first_changed is None and r["source_frame_sha256"]!=b["source_frame_sha256"]:first_changed=i
        if not is_eos:first=None
        if not r["updated"]:assert "projector_credit" not in r;continue
        d=r["projector_credit"];kind="EOS" if is_eos else "content";g=d["requested_gain"]
        assert math.isclose(g,.1*min(2.5,max(0.,r["requested_credit_gain"])),abs_tol=1e-12)
        assert d["before_sha256"]==actual_hash
        x=torch.tensor(d["feature"],dtype=torch.float32);e=torch.tensor(d["error"],dtype=torch.float32)
        assert x.shape==(W.shape[0],) and e.shape==(W.shape[1],) and torch.isfinite(x).all() and torch.isfinite(e).all()
        err=-torch.softmax(x@W,0);err[target]+=1.
        assert torch.allclose(err,e,atol=eps,rtol=2e-6)
        D=torch.outer(x,e);native_norm=float(D.double().norm())*g
        prev=W.clone();pair_before=_gap(first[1],W,first[2],eos) if is_eos and first else None
        terminal_before=_margin(x,W,eos) if is_eos else None
        if mode=="projector_native":assert d["factor"]==1. and d["applied_gain"]==g;scale=1.
        else:
            q=d["paired_guard"];scale=q["scale"];assert 0<=scale<=q["nominal_scale"]<=1 and d["factor"]==scale and d["applied_gain"]==g*scale
            use_pair=mode=="projector_paired_guard" and is_eos and first is not None
            assert q["pair_index"]==(first[0] if use_pair else None)
            assert q["guard_indices"]==[j for j,_,_ in history] and q["guard_count"]==len(history)
            coefficient=0.
            if use_pair:
                _,xx,col=first
                direction=float(xx.double()@(D[:,col].double()-D[:,eos].double()))
                coefficient=max(0.,-direction/(2.*float(xx.double().square().sum())))
                counterfactual_pair_losses+=int(direction<0.)
                compare_scalar(direction,q["native_pair_direction"],2e-10)
            else:assert q["native_pair_direction"] is None
            compare_scalar(coefficient,q["projection_coefficient"],2e-10)
            if q["projection_coefficient"]>0:
                # Independent rank-two reconstruction using the actual
                # certified multiplier, mathematically cross-check above.
                _,xx,col=first;DD=D.double()
                DD[:,col]+=q["projection_coefficient"]*xx.double()
                DD[:,eos]-=q["projection_coefficient"]*xx.double()
                D=DD.float();projected+=1;projected_nonzero+=int(q["write_nonzero"])
            assert float(D.double().norm())*g<=native_norm+TOL
            bound=1.
            for j,z,floor in history:
                scores=z.double()@W.double();slope=(z.double()@D.double())*g
                for c in range(len(scores)):
                    if c==eos:continue
                    current=float(scores[eos]-scores[c]);change=float(slope[eos]-slope[c])
                    assert current>=floor-eps
                    if change<0:bound=min(bound,max(0.,current-floor)/(-change))
            if not portable:compare_scalar(bound,q["nominal_scale"],1e-9)
            # Cross-backend replay authenticates chosen scalar and exact
            # receipt chain; local exact replay independently checks cap.
            assert 0<=q["backtracks"]<=13
            compare_scalar(scale,0. if q["backtracks"]==13 else q["nominal_scale"]*(.5**q["backtracks"]),1e-12)
            if scale<1.-1e-9:scaled+=1
            if not q["write_nonzero"]:blocked+=1
            compare_scalar(native_norm,q["native_update_norm"],eps)
            compare_scalar(float(D.double().norm())*g,q["projected_proposal_norm"],eps)
            compare_scalar(q["projected_proposal_norm"]*scale,q["requested_update_norm"],eps)
            assert q["requested_update_norm"]==d["requested_update_norm"]
        W.add_(D,alpha=d["applied_gain"]);actual_hash=d["after_sha256"]
        same=(data_sha256(W)==actual_hash);exact=exact and same
        if not portable:assert same
        applied=float((W.double()-prev.double()).norm())
        compare_scalar(applied,d["applied_delta_norm"],eps)
        if mode!="projector_native":
            q=d["paired_guard"];compare_scalar(applied,q["applied_delta_norm"],eps);assert q["applied_delta_norm"]<=q["native_update_norm"]+TOL
            if not portable:assert bool(torch.count_nonzero(W-prev)) is q["write_nonzero"]
            slack=min((_margin(z,W,eos)-floor for _,z,floor in history),default=None)
            compare_scalar(slack,q["min_floor_slack"],eps)
            if slack is not None:
                assert q["min_floor_slack"]>=-TOL and slack>=-eps
                min_slack=q["min_floor_slack"] if min_slack is None else min(min_slack,q["min_floor_slack"])
            floor_checks+=len(history)
            if is_eos:
                compare_scalar(terminal_before,q["current_eos_before"],eps);after=_margin(x,W,eos)
                compare_scalar(after,q["current_eos_after"],eps);assert q["current_eos_after"]>=q["current_eos_before"]-TOL
                if q["pair_index"] is not None:
                    compare_scalar(pair_before,q["first_gap_before"],eps);pair_after=_gap(first[1],W,first[2],eos)
                    compare_scalar(pair_after,q["first_gap_after"],eps);assert q["first_gap_after"]>=q["first_gap_before"]-TOL
            else:assert q["current_eos_before"] is q["current_eos_after"] is None
        if pair_before is not None:
            pair_after=_gap(first[1],W,first[2],eos);pair_gains.append(pair_after-pair_before)
        if is_eos:
            margin=_margin(x,W,eos)
            if mode!="projector_native":
                q=d["paired_guard"];compare_scalar(margin,q["new_terminal_margin"],eps);margin=q["new_terminal_margin"]
            floor=None if margin<=1e-5 else (max(.15,.5*margin) if margin>=.15 else .5*margin)
            if mode!="projector_native":compare_scalar(floor,q["new_terminal_floor"],eps)
            if floor is not None:
                natural_terminal+=1;history.append((i,x,floor))
        else:
            first=(i,x,target)
            if mode!="projector_native":assert q["new_terminal_margin"] is q["new_terminal_floor"] is None
        n=norms[kind];n["updates"]+=1;n["raw"]+=d["requested_update_norm"];n["native"]+=native_norm;n["applied"]+=d["applied_delta_norm"];n["gain"]+=d["applied_gain"]
    actual=torch.tensor(t["W"],dtype=torch.float32);assert data_sha256(actual)==actual_hash
    if portable:assert float((W-actual).abs().max())<2e-5
    else:assert exact and torch.equal(W,actual)
    assert sum(n["updates"] for n in norms.values())==t["updates"]
    end_preserved=sum(_margin(z,W,eos)>=floor-eps for _,z,floor in history)
    if mode!="projector_native":assert end_preserved==len(history)
    for i,(r,q,b) in enumerate(zip(t["chronology"],t["queries"],f["pilot"]["chronology"],strict=True)):
        assert r["stored"] and r["pair_index"]==q["pair_index"]==i
        assert r["chronology"]==b["chronology"] and r["terminal_tick"]==b["terminal_tick"] and r["terminal_frames"]==b["terminal_frames"]
        assert r["query_sha256"]==q["actual_query_sha256"]
    return dict(norms=norms,first_frame_divergence=first_changed,projector_sha256=data_sha256(actual),exact_reconstruction=exact,
        paired_events=len(pair_gains),paired_gap_mean_delta=sum(pair_gains)/len(pair_gains) if pair_gains else None,
        pair_gap_losses=sum(x<-eps for x in pair_gains),positive_pair_gains=sum(x>eps for x in pair_gains),
        historical_admitted=natural_terminal,historical_end_preserved=end_preserved,historical_row_checks=floor_checks,
        projected=projected,projected_nonzero=projected_nonzero,counterfactual_pair_losses=counterfactual_pair_losses,scaled=scaled,blocked_writes=blocked,min_floor_slack=min_slack)

def audit(raw,*,portable=False):
    result=common_audit(raw,portable=portable,modes=MODES,training_checker=checker,raw_status="ACTUAL_NATIVE_PAIRED_TERMINAL_CREDIT")
    path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase120_position_projector_credit_2026-12-29.json.gz"
    buf=gzip.decompress(path.read_bytes());old={f["seed"]:f for f in json.loads(buf)["fixtures"]}
    for f,r in zip(raw["fixtures"],result,strict=True):
        ref=old.get(f["seed"])
        r["CXX_reference"]=None if ref is None else dict(raw_sha256=hashlib.sha256(buf).hexdigest(),
            same_W0=ref["arms"]["projector_native"]["start_projector"]==f["arms"]["projector_native"]["start_projector"],
            same_ticks=ref["pilot"]["ticks"]==f["pilot"]["ticks"])
        if ref is not None:
            assert r["CXX_reference"]["same_W0"] and r["CXX_reference"]["same_ticks"]
            r["CXX_reference"]["half_eos"]={
                "margins":margin_summary(ref,ref["arms"]["projector_half_eos"]["fit"])[0],
                "natural_guards":len(ref["arms"]["projector_half_eos"]["protected"]),
                "held":outcomes(ref["arms"]["projector_half_eos"]["held_W0"],ref["eos_id"],ref["halt_id"],ref["retry_id"])}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_PAIRED_TERMINAL_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:
        for mode,v in r["arms"].items():print(r["seed"],mode,v["training"],v["status"],v["held"]["learned_phase_aligned"],flush=True)
if __name__=="__main__":main()

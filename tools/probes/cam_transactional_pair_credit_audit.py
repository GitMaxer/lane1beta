"""Audit actual pair-start gradients, delayed commit, norm and rival floors."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import torch
from tools.probes.cam_position_projector_credit_audit import audit as common_audit,training_audit
from ziwago.organism.trainer_handoff import data_sha256

MODES=("projector_native","projector_deferred","projector_deferred_guard")
TOL=2e-6

def gap(x,W,y,eos):
    z=x@W
    return float(z[y]-z[eos])

def margin(x,W,eos):
    z=x@W
    return float(z[eos]-max(z[i] for i in range(len(z)) if i!=eos))

def close(a,b,eps):
    assert (a is None)==(b is None)
    if a is not None:assert math.isclose(a,b,abs_tol=eps,rel_tol=1e-7),(a,b)

def checker(f,t,mode,*,portable=False):
    if mode=="projector_native":return training_audit(f,t,mode,portable=portable)
    W=torch.tensor(f["initial_projector"],dtype=torch.float32)
    rows=t["physical"];p=f["pilot"]["physical"];v=f["vocab"];eos=v.index(f["eos_id"])
    guarded=mode in ("projector_deferred_guard","projector_deferred_virtual_guard");eps=2e-5 if portable else TOL
    assert len(rows)==len(p)==80 and t["ticks"]==f["pilot"]["ticks"]
    assert len(t["chronology"])==len(t["queries"])==40
    history=[];actual_hash=data_sha256(W);exact=True;events=[];indices=[]
    staged=0;paired=0;content_only=0;terminal_only=0;empty=0;writes=0;blocked=0
    pair_gaps=[];term_gaps=[];first_changed=None;floor_checks=0;native_budget=0.;applied_norm=0.
    for i,(r,b) in enumerate(zip(rows,p,strict=True)):
        assert r["index"]==i and r["position"]==i%2 and r["target_token_id"]==b["target_token_id"]
        target=v.index(r["target_token_id"]);is_eos=target==eos
        assert r["target_is_eos"] is is_eos==(i%2==1)
        assert r["frame_tick_ids"]==b["frame_tick_ids"] and r["window_ticks"]==b["window_ticks"]
        assert r["tick_before"]==b["tick_before"] and r["tick_after"]==b["tick_after"]
        assert r["learning_observed"] and not r["recovery_credit_held"] and r["updated"] is r["any_eventful"]
        assert r["effective_credit_gain"]==r["requested_credit_gain"]
        assert r["update_count_delta"]==int(r["updated"])
        if first_changed is None and r["source_frame_sha256"]!=b["source_frame_sha256"]:first_changed=i
        if not is_eos:
            assert not events and not indices and r["transaction_start_sha256"]==actual_hash
            assert "projector_transaction" not in r
        if r["updated"]:
            d=r["projector_credit"];g=d["requested_gain"]
            assert math.isclose(g,.1*min(2.5,max(0.,r["requested_credit_gain"])),abs_tol=1e-12)
            assert d["before_sha256"]==d["after_sha256"]==actual_hash and d["staged"] is True and d["applied_delta_norm"]==0.
            x=torch.tensor(d["feature"],dtype=torch.float32);e=torch.tensor(d["error"],dtype=torch.float32)
            expected=-torch.softmax(x@W,0);expected[target]+=1.
            assert torch.allclose(e,expected,atol=eps,rtol=2e-6)
            events.append((x,e,g,target));indices.append(i);staged+=1
        else:assert "projector_credit" not in r
        if not is_eos:continue
        q=r["projector_transaction"]
        assert q["indices"]==indices and q["before_sha256"]==actual_hash and q["terminal_eventful"] is r["updated"]
        assert q["guard_indices"]==[j for j,_,_ in history]
        paired+=int(len(events)==2);content_only+=int(len(events)==1 and events[0][3]!=eos)
        terminal_only+=int(len(events)==1 and events[0][3]==eos);empty+=int(not events)
        first=events[0] if events and events[0][3]!=eos else None
        terminal=events[-1] if events and events[-1][3]==eos else None
        # Independently reconstruct the Frobenius sum of actual local proposals.
        D=torch.zeros_like(W,dtype=torch.float64);budget=0.
        for x,e,g,y in events:
            part=(x[:,None]*e[None,:]).double()*g
            D+=part;budget+=float(part.norm())
        close(budget,q["native_norm_budget"],eps);close(float(D.norm()),q["summed_norm"],eps)
        constraints=[]
        fb=None if first is None else gap(first[0],W,first[3],eos)
        tb=None if terminal is None else margin(terminal[0],W,eos)
        close(fb,q["first_gap_before"],eps);close(tb,q["current_eos_before"],eps)
        if first is not None:constraints.append((first[0],first[3],eos))
        if terminal is not None:
            z=terminal[0]@W;worst=max((k for k in range(len(z)) if k!=eos),key=lambda k:float(z[k]))
            constraints.append((terminal[0],eos,worst))
        coeffs=q["projection_coefficients"]
        assert len(coeffs)==(12*len(constraints) if guarded else 0)
        if guarded:
            for a,(x,y,c) in zip(coeffs,constraints*12,strict=True):
                norm=2.*float(x.double().square().sum())
                expected=max(0.,-float(x.double()@(D[:,y]-D[:,c]))/norm) if norm else 0.
                close(a,expected,eps if portable else 1e-10)
                assert a>=0.
                D[:,y]+=a*x.double();D[:,c]-=a*x.double()
        direction=D.float()
        close(float(direction.double().norm()),q["projected_norm"],eps)
        assert q["projected_norm"]<=budget+TOL
        bound=1.
        checks=history+([(i,terminal[0],tb)] if terminal is not None else []) if guarded else []
        for j,x,floor in history:
            assert margin(x,W,eos)>=floor-eps
        for j,x,floor in checks:
            z=x.double()@W.double();dz=x.double()@direction.double()
            for c in range(len(z)):
                if c==eos:continue
                g=float(z[eos]-z[c]);d=float(dz[eos]-dz[c])
                if d<0:bound=min(bound,max(0.,g-floor+TOL*.25)/-d)
        if not portable:close(bound,q["nominal_scale"],1e-8)
        scale=q["scale"];assert 0<=scale<=q["nominal_scale"]<=1 and 0<=q["backtracks"]<=13
        close(scale,0. if q["backtracks"]==13 else q["nominal_scale"]*.5**q["backtracks"],1e-12)
        if not guarded:assert scale==1. and q["backtracks"]==0
        old=W.clone();W.add_(direction,alpha=scale);actual_hash=q["after_sha256"]
        same=data_sha256(W)==actual_hash;exact=exact and same
        if not portable:assert same
        norm=float((W.double()-old.double()).norm());close(norm,q["applied_delta_norm"],eps)
        close(q["projected_norm"]*scale,q["requested_update_norm"],eps)
        if not portable:assert bool(torch.count_nonzero(W-old)) is q["write_nonzero"]
        assert q["applied_delta_norm"]<=q["native_norm_budget"]+TOL
        native_budget+=budget;applied_norm+=q["applied_delta_norm"]
        writes+=int(q["write_nonzero"]);blocked+=int(bool(events) and not q["write_nonzero"])
        fa=None if first is None else gap(first[0],W,first[3],eos)
        ta=None if terminal is None else margin(terminal[0],W,eos)
        close(fa,q["first_gap_after"],eps);close(ta,q["current_eos_after"],eps)
        if first is not None:pair_gaps.append(q["first_gap_after"]-q["first_gap_before"])
        if terminal is not None:term_gaps.append(q["current_eos_after"]-q["current_eos_before"])
        slack=min((margin(x,W,eos)-floor for _,x,floor in history),default=None)
        close(slack,q["min_floor_slack"],eps)
        if guarded:
            assert fb is None or q["first_gap_after"]>=q["first_gap_before"]-TOL
            assert tb is None or q["current_eos_after"]>=q["current_eos_before"]-TOL
            assert slack is None or slack>=-eps
        floor_checks+=len(history)
        val=q["current_eos_after"]
        floor=None if val is None or val<=1e-5 else (max(.15,.5*val) if val>=.15 else .5*val)
        close(floor,q["new_terminal_floor"],eps)
        if guarded and floor is not None:history.append((i,terminal[0],floor))
        events=[];indices=[]
    actual=torch.tensor(t["W"],dtype=torch.float32)
    assert data_sha256(actual)==actual_hash and staged==t["updates"]
    if portable:assert float((W-actual).abs().max())<2e-5
    else:assert exact and torch.equal(W,actual)
    assert paired+content_only+terminal_only+empty==40
    assert 2*paired+content_only+terminal_only==staged
    for i,(r,q,b) in enumerate(zip(t["chronology"],t["queries"],f["pilot"]["chronology"],strict=True)):
        assert r["stored"] and r["pair_index"]==q["pair_index"]==i
        assert r["chronology"]==b["chronology"] and r["terminal_tick"]==b["terminal_tick"] and r["terminal_frames"]==b["terminal_frames"]
        assert r["query_sha256"]==q["actual_query_sha256"]
    return dict(first_frame_divergence=first_changed,projector_sha256=actual_hash,exact_reconstruction=exact,
        staged_events=staged,transactions=40,paired=paired,content_only=content_only,terminal_only=terminal_only,empty=empty,
        writes=writes,blocked=blocked,first_gap_losses=sum(g<-TOL for g in pair_gaps),
        first_gap_mean=sum(pair_gaps)/len(pair_gaps) if pair_gaps else None,
        terminal_gap_losses=sum(g<-TOL for g in term_gaps),terminal_gap_mean=sum(term_gaps)/len(term_gaps) if term_gaps else None,
        historical_admitted=len(history),historical_row_checks=floor_checks,native_norm_budget=native_budget,applied_norm=applied_norm)

def audit(raw,*,portable=False):
    return common_audit(raw,portable=portable,modes=MODES,training_checker=checker,raw_status="ACTUAL_NATIVE_TRANSACTIONAL_PAIR_CREDIT",require_same_reference=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_TRANSACTIONAL_PAIR_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:
        for mode,v in r["arms"].items():print(r["seed"],mode,v["training"],v["status"],v["held"]["learned_phase_aligned"],flush=True)
if __name__=="__main__":main()

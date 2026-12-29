"""Independent audit of actual local transpose transport timing and native arms."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import torch

from tools.probes.cam_position_projector_credit_audit import audit as common_audit,training_audit
from tools.probes.cam_transactional_pair_credit_audit import checker as transactional_audit
from tools.probes.cam_pair_feedback_probe import MODES
from ziwago.organism.trainer_handoff import data_sha256


def feedback_audit(f,t,mode,*,portable=False):
    """Verify exact witnessed feedback vector and no hidden forward W write."""
    W=torch.tensor(f["initial_projector"],dtype=torch.float32)
    immediate=mode==MODES[1]
    eps=2e-5 if portable else 2e-6
    rows=t["physical"]
    events=[];start=None;actual_hash=data_sha256(W);start_hash=None
    seen=0;terminal_events=0;changed=0;terminal_with_first=0;norm=0.
    for i,r in enumerate(rows):
        if r["position"]==0:
            assert not events
            start=W.clone();start_hash=actual_hash
            assert r["feedback_pair_start_sha256"]==start_hash
        if r["updated"]:
            d=r["projector_credit"];receipt=r["local_feedback"]
            x=torch.tensor(d["feature"],dtype=torch.float32);e=torch.tensor(d["error"],dtype=torch.float32)
            g=d["requested_gain"];assert receipt["error"]==d["error"]
            assert d["before_sha256"]==receipt["forward_sha256"]==actual_hash
            assert receipt["pair_start_sha256"]==start_hash
            if r["position"]==0:
                selected=W
                assert receipt["feedback_sha256"]==actual_hash
            elif immediate:
                selected=start
                assert receipt["feedback_sha256"]==start_hash
            else:
                selected=start.clone()
                if events:
                    xx,ee,gg,_=events[0]
                    selected.add_(torch.outer(xx,ee),alpha=gg)
                assert actual_hash==start_hash
                if not portable:assert data_sha256(selected)==receipt["feedback_sha256"]
            ordinary=W@e;transport=selected@e
            expected=torch.tensor(receipt["native_transport"],dtype=torch.float32)
            used=torch.tensor(receipt["selected_transport"],dtype=torch.float32)
            assert torch.allclose(ordinary,expected,atol=eps,rtol=2e-6)
            assert torch.allclose(transport,used,atol=eps,rtol=2e-6)
            delta=float((used.double()-expected.double()).norm())
            assert math.isclose(delta,receipt["delta_norm"],abs_tol=1e-10)
            seen+=1
            if r["position"]==1:
                terminal_events+=1;terminal_with_first+=int(bool(events))
                changed+=int(delta>0.);norm+=delta
                if not events:assert delta==0.
            else:assert delta==0.
            events.append((x,e,g,f["vocab"].index(r["target_token_id"])))
            if immediate:
                W.add_(torch.outer(x,e),alpha=g)
                actual_hash=d["after_sha256"]
                if not portable:assert data_sha256(W)==actual_hash
            else:assert d["after_sha256"]==actual_hash
        else:
            assert "local_feedback" not in r and "projector_credit" not in r
        if r["position"]==1:
            if not immediate:
                q=r["projector_transaction"]
                D=torch.zeros_like(W,dtype=torch.float64)
                for x,e,g,_ in events:D+=(x[:,None]*e[None,:]).double()*g
                if q["projection_coefficients"]:
                    eos=f["vocab"].index(f["eos_id"])
                    normals=[]
                    if events and events[0][3]!=eos:
                        x,_,_,y=events[0];normals.append((x,y,eos))
                    if events and events[-1][3]==eos:
                        x=events[-1][0];z=x@W
                        rival=max((c for c in range(len(z)) if c!=eos),key=lambda c:float(z[c]))
                        normals.append((x,eos,rival))
                    for a,(x,y,c) in zip(q["projection_coefficients"],normals*12,strict=True):
                        D[:,y]+=a*x.double();D[:,c]-=a*x.double()
                W.add_(D.float(),alpha=q["scale"])
                actual_hash=q["after_sha256"]
                if not portable:assert data_sha256(W)==actual_hash
            events=[]
    assert not events and seen==t["updates"]
    expected=torch.tensor(t["W"],dtype=torch.float32)
    assert data_sha256(expected)==actual_hash
    if not portable:assert torch.equal(W,expected)
    else:assert torch.allclose(W,expected,atol=eps,rtol=2e-6)
    return dict(observed=seen,terminal_events=terminal_events,terminal_with_first=terminal_with_first,
                terminal_changed=changed,terminal_delta_norm_sum=norm)


def checker(f,t,mode,*,portable=False):
    if mode in MODES[:2]:
        result=training_audit(f,t,mode,portable=portable)
    else:
        result=transactional_audit(f,t,mode,portable=portable)
    result["feedback"]=(feedback_audit(f,t,mode,portable=portable) if mode in (MODES[1],MODES[3]) else None)
    if mode in (MODES[0],MODES[2]):
        assert all("local_feedback" not in r for r in t["physical"])
    return result


def audit(raw,*,portable=False):
    return common_audit(raw,portable=portable,modes=MODES,training_checker=checker,
        raw_status="ACTUAL_NATIVE_PAIR_FEEDBACK_FACTORIAL",require_same_reference=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_PAIR_FEEDBACK_FACTORIAL_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:
        for mode,v in r["arms"].items():print(r["seed"],mode,v["training"]["feedback"],v["fit_rows"],v["natural_guards"],v["status"],v["held"]["learned_phase_aligned"],flush=True)
if __name__=="__main__":main()

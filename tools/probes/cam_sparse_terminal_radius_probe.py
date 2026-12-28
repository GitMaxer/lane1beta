"""Detached required-radius bracket on actual archived native TRAIN banks.

Only full primal witness moves upper bound; strictly negative sparse dual
moves lower bound. Unknown results never move the bracket. No owner writes,
no held examples, no actual training or G3. Bounded deterministic search.
"""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import torch

from tools.probes.cam_sparse_terminal_margin_probe import original_bank
from tools.probes.cam_sparse_terminal_margin_audit import audit as audit_sparse
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def bounds(cases):
    lower=max([0.]+[c["receipt"]["radius"] for c in cases if c["receipt"]["status"]=="certified_infeasible"])
    upper=min([c["receipt"]["radius"] for c in cases if c["receipt"]["status"] in ("certified_feasible","already_satisfied")],default=None)
    if upper is not None and lower>=upper:raise RuntimeError("Contradictory numerical radius bracket")
    return lower,upper

def next_radius(cases):
    """Choose widest unexplored interval inside proved bounds, no unknown promotion."""
    lo,hi=bounds(cases)
    if hi is None:return None
    tested=sorted({lo,hi}|{c["receipt"]["radius"] for c in cases if lo<c["receipt"]["radius"]<hi})
    a,b=max(zip(tested,tested[1:]),key=lambda p:(p[1]-p[0],-p[0]))
    return (a+b)/2 if b-a>1e-5 else None

def run_fixture(f,name,digest,source):
    W,X,Y,T,eos=original_bank(f);v=W.shape[1];rivals=[i for i in range(v) if i!=eos and i not in set(Y.tolist())]
    cases=[];base_sha=data_sha256(W)
    def attempt(R):
        start=time.monotonic();C,r=solve_sparse_terminal_margin(W,X,Y,T,eos,SparseTerminalPolicy(radius=R,inner_iterations=2048));elapsed=time.monotonic()-start
        assert data_sha256(W)==base_sha
        changed=[];patch=[];candidate_sha=None
        if C is not None:
            changed=torch.where((C!=W).any(0))[0].tolist()
            patch=C[:,changed].tolist();candidate_sha=data_sha256(C)
        cases.append(dict(vocab=v,kind="actual_frozen_native_columns",lift_rivals=rivals,input_sha256=base_sha,
            candidate_sha256=candidate_sha,changed_columns=changed,candidate_patch=patch,solver_seconds=elapsed,receipt=r))
    for R in (1.75,2.):attempt(R)
    for _ in range(6):
        R=next_radius(cases)
        if R is None:break
        attempt(R)
    lower,upper=bounds(cases)
    print(f["seed"],[(c["receipt"]["radius"],c["receipt"]["status"]) for c in cases],lower,upper,flush=True)
    return dict(seed=f["seed"],capture_source_sha256=f["source_sha256"],capture_archive=name,capture_archive_sha256=digest,solver_source_sha256=source,
        bank_sha256=data_sha256([X,Y,T]),input_projector_sha256=base_sha,dense_reference={k:f["update"][k] for k in ("status","constraints","iterations","dual_upper","native_fp32_primal_lower","rounded_primal_lower","native_fp32_terminal_max_logit_drift")},
        cases=cases,certified_radius_lower=lower,certified_radius_upper=upper,attempt_budget=8)

def audit(raw,archive_dir):
    physical=audit_sparse(raw,archive_dir);result=[]
    for f,checked in zip(raw["fixtures"],physical,strict=True):
        assert len(f["cases"])<=f["attempt_budget"]==8 and len(f["cases"])==len(checked["cases"])
        history=[]
        for i,(case,witness) in enumerate(zip(f["cases"],checked["cases"],strict=True)):
            radius=case["receipt"]["radius"]
            if i<2:assert radius==(1.75,2.)[i]
            else:assert radius==next_radius(history)
            assert witness["status"]==case["receipt"]["status"]
            history.append(case)
        lo,hi=bounds(history)
        assert lo==f["certified_radius_lower"] and hi==f["certified_radius_upper"]
        result.append(dict(seed=f["seed"],lower=lo,upper=hi,attempts=[(x["receipt"]["radius"],x["receipt"]["status"]) for x in history],cases=checked["cases"]))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--audit-out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.audit_out.exists() or not 1<=len(a.archive)<=2:p.error("Bounded untouched output required")
    source=runtime_source_sha256();rows=[]
    for path in a.archive:
        buf=gzip.decompress(path.read_bytes());digest=hashlib.sha256(buf).hexdigest();raw=json.loads(buf)
        assert not raw["G3_tested"] and not raw["release_permitted"]
        rows.extend(run_fixture(f,path.name,digest,source) for f in raw["fixtures"])
    raw=dict(status="DETACHED_SPARSE_REQUIRED_RADIUS_BRACKET",fixtures=rows,G3_tested=False,release_permitted=False,
            actual_native_owner_writes=0,actual_native_training_ticks=0)
    buf=json.dumps(raw,separators=(",",":"),allow_nan=False).encode()
    report=audit(raw,a.archive[0].parent)
    with a.out.open("xb") as f:f.write(buf)
    with a.audit_out.open("x") as f:json.dump(dict(status="INDEPENDENT_REQUIRED_RADIUS_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),fixtures=report),f,indent=2,allow_nan=False)
if __name__=="__main__":main()

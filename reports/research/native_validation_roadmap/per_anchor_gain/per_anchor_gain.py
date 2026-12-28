"""Detached per-anchor LP feasibility on exact archived actual writer receipts.
No training, runtime hook, checkpoint, or inference. CLI takes raw v5 JSONL.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from scipy.optimize import linprog
import scipy
import torch

RAW_SHA256="cd7a39e5fc3c591c0ef9b05770c703ec2d31f9916a3ee506e6e5f92af083a0fd"
ARCHIVE_SHA256="831e9b9100073cf2ba6bdb539d9d7ae38a2558e925f9ee4539651840d0f2fc7f"
BASELINE_COMMIT="592a0134a5758ec39f599abcffb25c2ee0231e84"
FRACTIONS=(0.,.01,.05,.10,.25,.50,1.)
SOURCE_SHA={
 "ziwago/cognition/language/parts/regulators.py":"416d660322836d25df50779b267551758f721a71b55d80ecd5ed831723548979",
 "ziwago/cortex/next16_core.py":"0f494b85023f697406717a36b870c5bde4aef986f8ba16f969b03ea4616bad16",
}

def require(condition,reason):
    if not bool(condition):
        raise AssertionError(reason)

def numeric(b,C,f):
    b=np.asarray(b,dtype=np.float64)
    C=np.asarray(C,dtype=np.float64)
    if b.ndim!=1 or C.ndim!=2 or C.shape[1]!=len(b) or not len(b) or not C.shape[0]:
        raise ValueError("invalid coefficient geometry")
    if not np.isfinite(b).all() or not np.isfinite(C).all() or (b<0).any() or (C<0).any() or not np.any(b>0):
        raise ValueError("nonfinite, negative, or empty coefficients")
    if isinstance(f,bool) or not math.isfinite(f) or not 0<=f<=1:
        raise ValueError("budget fraction must be in [0,1]")
    sb=math.fsum(b.tolist())
    sums=np.array([math.fsum(c.tolist()) for c in C])
    if not np.isfinite(sb) or not np.isfinite(sums).all():
        raise ValueError("coefficient sum overflow")
    bn=b/sb
    cn=np.zeros_like(C)
    nonzero=sums>0
    cn[nonzero]=C[nonzero]/sums[nonzero,None]
    rhs=np.where(nonzero,f,0.)
    return b,C,sb,sums,bn,cn,rhs

def solve_lp(b,C,f):
    b,C,sb,sums,bn,cn,rhs=numeric(b,C,f)
    # Normalize objective and each nonzero constraint before HiGHS; a zero
    # row is unconstraining with exactly zero RHS. Single numerical solver.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        r=linprog(-bn,A_ub=cn,b_ub=rhs,bounds=(0,1),method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9,"threads":1})
    if not r.success:
        raise RuntimeError(f"LP refused: {r.status} {r.message}")
    g=np.asarray(r.x)
    primal_violation=max(0.,float(np.max(cn@g-rhs)),float(np.max(-g)),float(np.max(g-1)))
    require(primal_violation<=2e-8,"primal violation")
    # Max problem dual: lambda >=0 for constraint rows, mu >=0 for g<=1.
    # Repair numerical dual undershoot with a nonnegative coordinate allowance;
    # nextafter upward makes the bound conservative in represented arithmetic.
    lam=np.maximum(-r.ineqlin.marginals,0.)
    mu=np.maximum(-r.upper.marginals,0.)
    residual=bn-(cn.T@lam+mu)
    dual_gap_before=float(np.maximum(residual,0.).max())
    mu+=np.maximum(residual,0.)
    mu=np.nextafter(mu,np.inf)
    dual_violation=max(0.,float(np.max(bn-cn.T@lam-mu)))
    require(dual_violation<=2e-12,"dual residual")
    lower=float(bn@g)
    upper=float(rhs@lam+mu.sum())
    # This independent numerical interval is tolerance-qualified, not an
    # exact mathematical proof under roundoff. Exact alias certificate below.
    require(upper-lower>=-2e-8 and upper-lower<=2e-8,"numerical gap")
    return dict(g=g.tolist(),primal=lower,dual_bound=upper,duality_gap=upper-lower,
                primal_max_violation=primal_violation,dual_max_violation=dual_violation,
                dual_correction_max=dual_gap_before,lambda_constraint=lam.tolist(),
                mu_upper=mu.tolist(),constraint_cost_fraction_normalized=(cn@g).tolist())

def rational(x):
    return Fraction(float(x))

def exact_alias_certificate(b,C,f):
    b,C,*_=numeric(b,C,f)
    aliases=[i for i,c in enumerate(C) if np.array_equal(c,b)]
    if not aliases:
        return None
    # Exact rational arithmetic on each FP64 coefficient as represented;
    # uniform g=f makes every constraint an equality including zero rows.
    g=np.full(len(b),f,dtype=np.float64)
    ff=rational(f)
    for row in C:
        q=[rational(v) for v in row]
        require(sum(x*rational(gi) for x,gi in zip(q,g))==ff*sum(q),
                "uniform exact rational feasibility")
    bb=[rational(v) for v in b]
    bound=ff*sum(bb)
    require(sum(v*rational(gi) for v,gi in zip(bb,g))==bound,
            "uniform exact objective")
    # Dual certificate in original unnormalized coordinates: choose one
    # identical c=b row, multiplier exactly 1; all others/upper bounds=0.
    multipliers=[int(i==aliases[0]) for i in range(len(C))]
    return dict(alias_indices=aliases,uniform_g=g.tolist(),dual_multipliers=multipliers,
                exact_bound=str(bound),exact_bound_float=float(bound),
                exact_normalized_bound=str(ff),uniform_exact_feasible=True,
                c_equals_b_elementwise=True)

def compact_update(analysis,g):
    # Reproduce only the native immediate FP32 basal active-row matrix
    # arithmetic using exact archived operands, not full W or shield owner.
    # Native scale, native gain times multiplier, then prior attenuation,
    # then index_add in the unique original row order. No later writers.
    w=analysis["writer"]
    d=torch.tensor(w["d"],dtype=torch.float32)
    e=torch.tensor(w["error"],dtype=torch.float32)
    a=torch.tensor(w["native_gain"],dtype=torch.float32)
    h=torch.tensor(w["attenuation"],dtype=torch.float32)
    before=torch.tensor(analysis["stock_before_active_rows"],dtype=torch.float32)
    mult=torch.tensor(g,dtype=torch.float32)
    require(before.shape==(len(d),len(e)) and mult.shape==d.shape,"compact geometry")
    require(len(set(w["rows"]))==len(w["rows"]),"nonunique writer rows")
    delta=torch.outer(d,e)*float(w["scale"])
    delta=delta*(a*mult).unsqueeze(1)
    delta=delta*h.unsqueeze(1)
    after=before.clone()
    after.index_add_(0,torch.arange(len(d)),delta)
    return before,after,e

def bytes_equal(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.numpy().tobytes()==b.numpy().tobytes()

def projected(analysis,A,g):
    before,after,e=compact_update(analysis,g)
    delta=after.double()-before.double()
    ed=e.double()
    direction=(delta@ed)/(ed.square().sum()*analysis["writer"]["scale"])
    return (torch.as_tensor(A,dtype=torch.float64)@direction).tolist(),after.tolist()

def build_coefficients(anchors,a):
    w=a["writer"]
    rows=w["rows"]
    d=torch.tensor(w["d"],dtype=torch.float64)
    gain=torch.tensor(w["native_gain"],dtype=torch.float64)
    h=torch.tensor(w["attenuation"],dtype=torch.float64)
    content=[x for x in anchors if x["position"]==0]
    A=[]
    for x in content:
        require(len(set(x["rows"]))==len(x["rows"]),"duplicate old row")
        old=dict(zip(x["rows"],x["d"]))
        A.append([old.get(row,0.) for row in rows])
    A=torch.tensor(A,dtype=torch.float64)
    b=d.square()*gain*h
    C=A*d*gain*h
    # Reproduce original aggregate operation/rounding order separately.
    weighted=torch.tensor(a["alpha"],dtype=torch.float64)@A
    c=weighted*d*gain*h
    require(torch.equal(b,torch.tensor(a["b"],dtype=torch.float64)),"stored b mismatch")
    require(torch.equal(c,torch.tensor(a["c"],dtype=torch.float64)),"stored aggregate c mismatch")
    return content,A.numpy(),b.numpy(),C.numpy()

def read_receipt(raw):
    require(hashlib.sha256(raw).hexdigest()==RAW_SHA256,"not exact archived v5 receipt")
    rows=[json.loads(line) for line in raw.splitlines()]
    require(len(rows)==6 and rows[0]["seed"]==71 and rows[0]["source"]["source_checkout_sha"]==
            "30bda21e216b1053e730d6742d43dbf687bda868","baseline mismatch")
    require(rows[-1]["initial_exact_restore"] and rows[-1]["release_permitted"] is False,
            "baseline not restored or release permitted")
    return rows

def analyze(raw):
    R=read_receipt(raw)
    anchors=R[1]["captured_train_anchors"]
    results=[]
    for r in R[2:4]:
        a=r["analysis"]
        require(a["stock_replay_exact"] and r["physical_frame_parity"] and r["exact_A_restore"],
                "baseline writer not qualified")
        content,A,b,C=build_coefficients(anchors,a)
        sums=C.sum(axis=1)
        w=a["writer"]
        support=[]
        for i,x in enumerate(content):
            if np.array_equal(C[i],b):
                require(x["rows"]==w["rows"] and x["d"]==w["d"],"not full drive alias")
                require(x["q_sha"]==w["q_sha"] and x["target"]!=w["target"],"not query collision")
                support.append(dict(old_id=x["case"],old_target=x["target"],new_id=w["case"],
                   new_target=w["target"],q_sha=w["q_sha"],full_rows_identical=True,
                   full_d_values_identical=True,c_equals_b=True))
        require(len(support)==1,"exactly one alias expected in this pinned fixture")
        same_read_count=0
        for arm in a["arms"]:
            old=next(x for x in arm["reads"] if x["case"]==support[0]["old_id"] and x["position"]==0)
            new=next(x for x in arm["reads"] if x["case"]==w["case"] and x["position"]==0)
            require(old["before"]["logits"]==new["before"]["logits"] and
                    old["after"]["logits"]==new["after"]["logits"],
                    "actual archive did not corroborate identical fixed basal read")
            same_read_count+=1
        support[0]["actual_archived_fixed_basal_read_pairs_identical"]=same_read_count
        _,allone,_=compact_update(a,np.ones_like(b))
        require(bytes_equal(allone,torch.tensor(a["stock_after_active_rows"],dtype=torch.float32)),
                "stock compact FP32 row arithmetic mismatch")
        _,allzero,_=compact_update(a,np.zeros_like(b))
        require(bytes_equal(allzero,torch.tensor(a["stock_before_active_rows"],dtype=torch.float32)),
                "zero gate changed compact weight")
        results.append(dict(kind="writer",case=w["case"],b=b.tolist(),C=C.tolist(),
                anchor_ids=[x["case"] for x in content],anchor_cost_sums=sums.tolist(),
                aliases=support,stock_rows_exact=True,zero_rows_exact=True,
                archive_stock_full_writer_exact=a["stock_replay_exact"],
                baseline_physical_frame_parity=r["physical_frame_parity"]))
        for f in FRACTIONS:
            cert=exact_alias_certificate(b,C,f)
            require(cert is not None,"alias proof absent")
            lp=solve_lp(b,C,f)
            require(abs(lp["primal"]-f)<=2e-8 and abs(lp["dual_bound"]-f)<=2e-8,
                    "LP and structural optimum disagree")
            glob=next(x for x in a["arms"] if x["mode"]=="global" and x["budget_fraction"]==f)
            agg=next(x for x in a["arms"] if x["mode"]=="optimal" and x["budget_fraction"]==f)
            g=np.array(cert["uniform_g"])
            require(bytes_equal(torch.tensor(g,dtype=torch.float32),
                                torch.tensor(glob["g"],dtype=torch.float32)),
                    "uniform canonical multiplier differs from archived global receipt")
            actual,after=projected(a,A,g)
            recorded=[x["projected_actual"] for x in glob["reads"] if x["position"]==0 and x["case"] in [v["case"] for v in content]]
            require(len(recorded)==4 and max(abs(x-y) for x,y in zip(actual,recorded))<2e-17,
                    "compact rounded projected costs mismatch recorded actual global arm")
            positive=sums>0
            agg_cost=C@np.array(agg["g"])
            agg_fraction=np.divide(agg_cost,sums,out=np.zeros_like(sums),where=positive)
            actual_f=np.divide(actual,sums,out=np.zeros_like(sums),where=positive)
            # Numerical LP can choose arbitrary alternative optimum. No score
            # inference from its nonuniform rows; report only actual archived
            # global ranks for our exact same FP32 canonical choice.
            results.append(dict(kind="budget",case=w["case"],fraction=f,certificate=cert,numerical_lp=lp,
                aggregate_benefit_fraction=agg["analytic_benefit_fraction"],
                aggregate_anchor_cost_fractions=agg_fraction.tolist(),
                aggregate_violating_anchor_ids=[content[i]["case"] for i in range(4) if agg_fraction[i]>f+2e-8],
                canonical_uniform_costs_rounded=actual,canonical_uniform_cost_fraction_rounded=actual_f.tolist(),
                maximum_rounded_fraction_excess=float(np.maximum(actual_f-f,0.).max()),
                archived_global_basal_ranks=[dict(case=x["case"],before=x["before"]["rank"],after=x["after"]["rank"])
                                           for x in glob["reads"] if x["position"]==0],
                archived_aggregate_basal_ranks=[dict(case=x["case"],before=x["before"]["rank"],after=x["after"]["rank"])
                                               for x in agg["reads"] if x["position"]==0],
                canonical_compact_rows_after=after,compact_global_projected_costs_match=True,
                scope="exact represented-coefficient local proof; rounded compact row replay; archived actual global rank only"))
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("receipt",help="exact archived v5 JSONL or '-' for stdin")
    parser.add_argument("--repo-root",default=".")
    args=parser.parse_args()
    torch.set_num_threads(1)
    src={}
    for path,expected in SOURCE_SHA.items():
        actual=hashlib.sha256((Path(args.repo_root)/path).read_bytes()).hexdigest()
        require(actual==expected,"native writer source changed: "+path)
        src[path]=actual
    raw=sys.stdin.buffer.read() if args.receipt=="-" else Path(args.receipt).read_bytes()
    rows=analyze(raw)
    meta=dict(kind="manifest",prior_commit=BASELINE_COMMIT,archive_sha256=ARCHIVE_SHA256,
              raw_sha256=hashlib.sha256(raw).hexdigest(),native_source_sha256=src,
              actual_checkout=subprocess.check_output(["git","-C",args.repo_root,"rev-parse","HEAD"],text=True).strip(),
              torch=torch.__version__,scipy=scipy.__version__,frac=list(FRACTIONS),solver="HiGHS normalized LP + exact alias certificate",
              source_scope="prior actual captured writer receipts only; no new native run, no live or shield owner replay")
    for x in [meta]+rows:
        print(json.dumps(x,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()

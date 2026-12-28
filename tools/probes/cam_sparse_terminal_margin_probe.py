"""Detached scalability on actual archived TRAIN banks and artificial rival lifts.

Only the original 31-column feature banks are native observations. Lifts copy
existing non-target rival columns; they are numerical memory stress, NOT a
native vocabulary, new acquisition, native training, output or G3.
"""
import argparse,gzip,hashlib,json,time
try:import resource
except ImportError:resource=None
from pathlib import Path
import torch

from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,solve_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def original_bank(f):
    m={(r["key"],r["world"]):r for r in f["fit"]};v=f["fit"][0]["observed"][0]["vocab"]
    assert all(j in f["train_keys"] and j not in f["held_keys"] for j,w,p in f["selected"]+f["protected"])
    W=torch.tensor(f["start_projector"],dtype=torch.float32)
    X=torch.tensor([m[j,w]["conditional"][p]["feature"] for j,w,p in f["selected"]],dtype=torch.float32)
    Y=torch.tensor([v.index(m[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in f["selected"]],dtype=torch.long)
    T=torch.tensor([m[j,w]["conditional"][p]["feature"] for j,w,p in f["protected"]],dtype=torch.float32)
    eos=v.index(f["eos_id"])
    return W,X,Y,T,eos

def lift(W,Y,eos,vocab,*,convex=False):
    base=W.shape[1];rivals=[i for i in range(base) if i!=eos and i not in set(Y.tolist())]
    if vocab<base or not rivals:raise ValueError("Invalid lift geometry")
    if vocab==base:return W.clone(),rivals
    out=torch.empty((W.shape[0],vocab),dtype=W.dtype)
    out[:,:base]=W
    # Block copies avoid the entire repeated source matrix temporary.
    for lo in range(base,vocab,512):
        hi=min(vocab,lo+512)
        ids=list(range(lo-base,hi-base));cols=[rivals[i%len(rivals)] for i in ids]
        if convex:
            other=[rivals[(i//len(rivals)+i+1)%len(rivals)] for i in ids]
            alpha=torch.tensor([((i*2654435761)%1023+1)/1024 for i in ids],dtype=torch.float32)
            out[:,lo:hi]=W[:,cols]*alpha[None,:]+W[:,other]*(1.-alpha[None,:])
        else:out[:,lo:hi]=W[:,cols]
    return out,rivals

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--vocabs",type=int,nargs="+",default=[31,1024,8192,50257]);p.add_argument("--convex-lift",action="store_true");a=p.parse_args()
    if a.out.exists() or not 1<=len(a.archive)<=2 or len(set(a.vocabs))!=len(a.vocabs) or len(a.vocabs)>4:p.error("Bounded untouched output required")
    results=[];source=runtime_source_sha256()
    for path in a.archive:
        buf=gzip.decompress(path.read_bytes());archive_digest=hashlib.sha256(buf).hexdigest();raw=json.loads(buf)
        assert not raw["release_permitted"] and not raw["G3_tested"]
        for f in raw["fixtures"]:
            W,X,Y,T,eos=original_bank(f)
            st=time.monotonic();dense,dense_receipt=solve_terminal_margin(W,X,Y,T,eos,TerminalMarginPolicy(max_iterations=8192));dense_time=time.monotonic()-st
            assert dense_receipt["status"]==f["update"]["status"]
            row=dict(seed=f["seed"],capture_source_sha256=f["source_sha256"],capture_archive=path.name,capture_archive_sha256=archive_digest,
                     solver_source_sha256=source,bank_sha256=data_sha256([X,Y,T]),input_projector_sha256=data_sha256(W),
                     dense_reference={k:dense_receipt[k] for k in ("status","constraints","iterations","dual_upper","native_fp32_primal_lower","rounded_primal_lower","native_fp32_terminal_max_logit_drift")},
                     dense_reference_seconds=dense_time,cases=[])
            del dense
            for vocab in a.vocabs:
                base,rivals=lift(W,Y,eos,vocab,convex=a.convex_lift);digest=data_sha256(base)
                start=time.monotonic();C,receipt=solve_sparse_terminal_margin(base,X,Y,T,eos,SparseTerminalPolicy(inner_iterations=2048));elapsed=time.monotonic()-start
                assert data_sha256(base)==digest
                changed=[];patch=[];candidate_sha=None
                if C is not None:
                    changed=torch.where((C!=base).any(0))[0].tolist()
                    patch=C[:,changed].tolist();candidate_sha=data_sha256(C)
                    assert receipt["status"]=="certified_feasible"
                row["cases"].append(dict(vocab=vocab,kind="actual_frozen_native_columns" if vocab==W.shape[1] else ("detached_synthetic_convex_rivals" if a.convex_lift else "detached_synthetic_duplicate_rivals"),
                    lift_rivals=rivals,input_sha256=digest,candidate_sha256=candidate_sha,changed_columns=changed,candidate_patch=patch,
                    solver_seconds=elapsed,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else None,receipt=receipt))
                print(f["seed"],vocab,receipt["status"],len(receipt["rounds"]),max((r["active_constraints"] for r in receipt["rounds"]),default=0),receipt["scan"]["native_fp32_primal_lower"],round(elapsed,3),flush=True)
                del base,C
            results.append(row)
    with a.out.open("x") as f:json.dump(dict(status="DETACHED_SPARSE_TERMINAL_MARGIN_SCALABILITY",fixtures=results,G3_tested=False,release_permitted=False,
            actual_native_owner_writes=0,actual_native_training_ticks=0),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

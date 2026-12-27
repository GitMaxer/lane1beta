"""Offline sampling/rank certificates for genuine tiny CPU native decoder reads.

No G3, GPU, trainer, learning or release.  Coordinates are fixed before the
native queries; only the explicitly labeled pivot selector can inspect rows.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import validate_zonal_destination_support
from tools.probes.nightlab_round05_native_response import fixture, _mesh_receipt
from tools.probes.mesh_delivery_audit import audit_mesh_delivery

BLOCKS = ((0,64),(64,128),(128,384),(384,512),(512,516))
BUDGETS = (4,8,16,32,64)
REL_TOL = 1e-6
ABS_TOL = 1e-10


def capture_reads(*, seed=19, sequences=6, windows=3):
    if not 2 <= sequences <= 6 or not 1 <= windows <= 3:
        raise ValueError("bounded tiny fixture only")
    core = fixture(seed, capacitance=2., ff_strength=.05, dwell=6)
    anchor = core.export_runtime_state()
    anchor_sha = data_sha256(anchor)
    loop = core.spiking_language_loop
    mesh = core.moe_cortex.synaptic_mesh
    map_sha = _mesh_receipt(mesh)
    rng = torch.Generator().manual_seed(seed+500)
    inputs = [.025 + .15*torch.rand(64,generator=rng) for _ in range(sequences*windows)]
    routes = [(0,1),(1,2),(0,2)]
    rows = []
    receipts = []
    start = time.perf_counter()
    repeat_rows=[]
    repeat_receipts=[]
    for query in range(sequences+1):
        seq=query%sequences
        replay=query==sequences
        dest_rows=repeat_rows if replay else rows
        dest_receipts=repeat_receipts if replay else receipts
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state()) == anchor_sha
        route = routes[seq%len(routes)]
        ticks = []
        first_tick = int(core.chemistry.tick)
        try:
            for pos in range(windows):
                x = inputs[seq*windows+pos]
                out = core.life.present(core,x,plastic_override=False,
                    hippocampal_learning_override=False,route_lock_ids=list(route))
                out.language_onset = pos==0
                validate_zonal_destination_support(loop,out)
                audit_mesh_delivery(out.zone_event_frames,mesh.zone_targets,
                    mesh.zone_connection_weights,frozen_map_declared=True)
                scores = loop.predict(out,loop.token_ids).detach().clone()
                read = loop.decoder_input(loop.last_features).detach().clone()
                assert read.numel()==516 and read.ndim==1
                assert torch.equal(scores,(read.to(loop.w_projector)@loop.w_projector).to(scores))
                assert read.isfinite().all() and scores.isfinite().all()
                frames = out.zone_event_frames
                ticks.extend(int(f.tick_id) for f in frames)
                dest_rows.append(read)
                dest_receipts.append(dict(sequence=seq,position=pos,route=list(route),
                    ticks=[int(f.tick_id) for f in frames],
                    eventful=bool(loop.last_spike_nonzero),
                    feature_sha=data_sha256(loop.last_features),
                    read_sha=data_sha256(read),score_sha=data_sha256(scores),
                    input_sha=data_sha256(x)))
            assert len(ticks)==int(core.chemistry.tick)-first_tick
            assert _mesh_receipt(mesh)==map_sha
            dest_receipts[-1]["end_state_sha"]=data_sha256(core.export_runtime_state())
        finally:
            core.load_runtime_state(anchor,remove_missing_attributes=True)
            restored=data_sha256(core.export_runtime_state())
            assert restored==anchor_sha
        dest_receipts[-1]["restored_sha"]=restored
    assert repeat_receipts==receipts[:windows], "first trajectory failed exact same-owner replay"
    assert data_sha256(torch.stack(repeat_rows))==data_sha256(torch.stack(rows[:windows]))
    tensor=torch.stack(rows)
    return tensor,dict(anchor_sha=anchor_sha,raw_trace_sha=data_sha256(tensor),
        receipts=receipts,positions=len(rows),sequences=sequences,
        repeated_receipts=repeat_receipts,same_owner_repeat_exact=True,
        physical_ticks=sum(len(r["ticks"]) for r in receipts),
        eventful_positions=sum(r["eventful"] for r in receipts),
        repeated_physical_ticks=sum(len(r["ticks"]) for r in repeat_receipts),
        exact_rollbacks=sequences+1,native_capture_seconds=time.perf_counter()-start)


def row_gram_chunks(matrix,block=32):
    """Streaming XX^T: no D×D covariance, no full FP64 copy required."""
    if matrix.ndim!=2 or matrix.shape[1]==0 or block<1:
        raise ValueError("nonempty width and positive block required")
    g=np.zeros((matrix.shape[0],matrix.shape[0]),dtype=np.float64)
    for begin in range(0,matrix.shape[1],block):
        part=np.asarray(matrix[:,begin:begin+block],dtype=np.float64)
        g+=part@part.T
    return g



def gram_action_chunks(matrix,vector,block=32):
    """Matrix-free Gram action, storing no square Gram or feature covariance."""
    if matrix.ndim!=2 or matrix.shape[1]==0 or block<1:
        raise ValueError("nonempty width and positive block required")
    vector=np.asarray(vector,dtype=np.float64)
    if vector.shape!=(matrix.shape[0],) or not np.isfinite(vector).all():
        raise ValueError("finite row-space vector required")
    result=np.zeros_like(vector)
    for begin in range(0,matrix.shape[1],block):
        part=np.asarray(matrix[:,begin:begin+block],dtype=np.float64)
        result+=part@(part.T@vector)
    return result


def solve_matrix_free_gram(matrix,b,*,rtol=1e-12):
    """Tiny SPD-only CG diagnostic; verify the true residual independently."""
    b=np.asarray(b,dtype=np.float64)
    if b.shape!=(matrix.shape[0],) or not np.isfinite(b).all() or not 0<rtol<1:
        raise ValueError("finite row-space target and relative tolerance required")
    x=np.zeros_like(b)
    if np.linalg.norm(b)==0:
        return x,0,0.,True
    r=b.copy(); p=r.copy(); old=float(r@r)
    limit=float(np.linalg.norm(b))*rtol
    for i in range(4*len(b)):
        ap=gram_action_chunks(matrix,p)
        denom=float(p@ap)
        if denom<=0 or not np.isfinite(denom):
            break
        step=old/denom
        x+=step*p
        r-=step*ap
        new=float(r@r)
        if np.sqrt(new)<=limit:
            actual=float(np.linalg.norm(gram_action_chunks(matrix,x)-b))
            return x,i+1,actual,actual<=2*limit
        p=r+(new/old)*p
        old=new
    actual=float(np.linalg.norm(gram_action_chunks(matrix,x)-b))
    return x,i+1,actual,actual<=2*limit


def pivot_indices(x,budget):
    """Deterministic residual-column pivoting; training rows only."""
    a=np.asarray(x,dtype=np.float64)
    rem=a.copy()
    selected=[]
    pivot_floor=(np.linalg.norm(a,ord=2)*REL_TOL)**2
    for i in range(min(budget,a.shape[1])):
        ns=np.einsum("ij,ij->j",rem,rem)
        ns[selected]=-1
        j=int(np.argmax(ns))
        if ns[j]<=pivot_floor:
            # After the numerically resolved training span is exhausted,
            # take remaining columns in fixed index order, not noise pivots.
            selected.extend(j for j in range(a.shape[1]) if j not in selected)
            break
        selected.append(j)
        if ns[j]>0:
            q=rem[:,j]/np.sqrt(ns[j])
            rem-=np.outer(q,q@rem)
    return selected[:budget]


def balanced(budget):
    """Round-robin quantile sample over all five actual feature blocks."""
    blocks=[list(np.linspace(a,b-1,min(b-a,budget),dtype=int)) for a,b in BLOCKS]
    return [int(blocks[j][i]) for i in range(budget)
            for j in range(len(blocks)) if i<len(blocks[j])][:budget]


def norm_or_none(value,base):
    return float(value/base) if base>0 else None


def analyze(native):
    x=np.asarray(native,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=516 or len(x)<3 or not np.isfinite(x).all():
        raise ValueError("finite native 516-D trace with at least three rows required")
    # Native read rank only, not centered/nonlinear or a Jacobian.
    U,S,Vh=np.linalg.svd(x,full_matrices=False)
    threshold=max(ABS_TOL,REL_TOL*float(S[0]))
    rank=int((S>threshold).sum())
    g=row_gram_chunks(native)
    direct=x@x.T
    eig=np.linalg.eigvalsh(g)[::-1]
    ge=np.sqrt(np.clip(eig,0,None))
    train=x[:len(x)*2//3]
    hold=x[len(train):]
    assert len(hold)>0
    fullnorm=np.linalg.norm(x)
    results=[]
    for budget in BUDGETS:
        choices=dict(prefix=list(range(budget)),
            uniform=np.linspace(0,x.shape[1]-1,budget,dtype=int).tolist(),
            balanced=balanced(budget),
            train_pivot=pivot_indices(train,budget))
        for name,ids in choices.items():
            assert len(ids)==len(set(ids))==budget
            sub=x[:,ids]
            su,ss,_=np.linalg.svd(sub,full_matrices=True)
            sampled_rank=int((ss>threshold).sum())
            # Certificate: an explicit unit coefficient vector in the
            # discarded left singular space has negligible sampled norm,
            # but a measured full trace norm (operator-norm maximum).
            null=su[:,sampled_rank:]
            if null.shape[1]:
                residual=null.T@x
                ru,rs,_=np.linalg.svd(residual,full_matrices=False)
                w=null@ru[:,0]
                witness=dict(coefficients=w.tolist(),unit_norm=float(np.linalg.norm(w)),
                    sampled_l2=float(np.linalg.norm(w@sub)),
                    full_l2=float(np.linalg.norm(w@x)))
                # Artificial score-displacement target b=w on this frozen
                # native matrix; never a token label. If X has full row rank,
                # the Gram-system minimum-norm materialization is exact.
                # Any limited sampled step obeys ||b-Xs d|| >=
                # 1 - ||w^T Xs|| ||d|| for unit w.
                if rank==len(x) and eig[-1]>100*np.finfo(np.float64).eps*eig[0]:
                    lam=np.linalg.solve(g,w)
                    mf,iterations,mf_residual,mf_ok=solve_matrix_free_gram(native,w)
                    delta=x.T@lam
                    ref=Vh.T@((U.T@w)/S)
                    delta_norm=float(np.linalg.norm(delta))
                    sampled_floor=max(0.,1.-float(np.linalg.norm(w@sub))*2*delta_norm)
                    sampled_truncated=np.linalg.pinv(sub,rcond=threshold/ss[0])@w if ss[0]>0 else np.zeros(len(ids))
                    witness["artificial_response_target"]=dict(
                        full_minimum_step_l2=delta_norm,
                        full_gram_residual_l2=float(np.linalg.norm(g@lam-w)),
                        full_materialized_residual_l2=float(np.linalg.norm(x@delta-w)),
                        full_step_svd_agreement_l2=float(np.linalg.norm(ref-delta)),
                        matrix_free_iterations=iterations,
                        matrix_free_cg_residual_l2=mf_residual,
                        matrix_free_cg_verified=bool(mf_ok),
                        matrix_free_step_agreement_l2=float(np.linalg.norm(x.T@mf-delta)),
                        sampled_least_squares_residual_l2=float(np.linalg.norm(sub@sampled_truncated-w)),
                        sampled_residual_lower_bound_at_twice_full_step=sampled_floor,
                        sampled_step_cap=2*delta_norm)
                omitted=float(np.linalg.norm(residual))
            else:
                witness=None;omitted=0.
            fit=np.linalg.pinv(train[:,ids],rcond=REL_TOL)@train
            # Separate held-out sequences. Reconstruction is diagnostic only,
            # not a score or generalization claim.
            held_err=np.linalg.norm(hold[:,ids]@fit-hold)
            results.append(dict(budget=budget,method=name,indices=ids,
                rank=sampled_rank,condition=float(ss[0]/ss[sampled_rank-1]) if sampled_rank else None,
                full_condition=float(S[0]/S[rank-1]) if rank else None,
                relative_omitted_rowspace=norm_or_none(omitted,fullnorm),
                held_relative_reconstruction_error=norm_or_none(held_err,np.linalg.norm(hold)),
                sampled_native_energy_fraction=float(np.linalg.norm(sub)**2/fullnorm**2) if fullnorm else None,
                witness=witness))
    groups=[]
    for begin,end in BLOCKS:
        bs=np.linalg.svd(x[:,begin:end],compute_uv=False)
        groups.append(dict(start=begin,stop=end,rank=int((bs>threshold).sum()),
            energy_fraction=float(np.linalg.norm(x[:,begin:end])**2/fullnorm**2) if fullnorm else None))
    n,d=x.shape
    return dict(shape=[n,d],rank=rank,threshold=threshold,singular_values=S.tolist(),
        gram_rank=int((ge>threshold).sum()),gram_singular_values=ge.tolist(),
        gram_max_abs_error=float(np.max(np.abs(g-direct))),
        gram_relative_frobenius=norm_or_none(np.linalg.norm(g-direct),np.linalg.norm(direct)),
        gram_spectrum_max_abs_error=float(np.max(np.abs(S-ge[:len(S)]))),
        full_condition=float(S[0]/S[rank-1]) if rank else None,
        group_ablation=groups,results=results,train_rows=len(train),heldout_rows=len(hold),
        storage_bytes=dict(full_fp64_read=n*d*8,explicit_coordinate_covariance=d*d*8,
            row_gram=n*n*8,streaming_fp64_block=n*min(32,d)*8,
            gram_plus_product_and_block=(2*n*n+n*min(32,d))*8,
            matrix_free_action_block_and_vectors=(n*min(32,d)+3*n+min(32,d))*8),
        storage_note="Working arrays only: native input/receipt storage excluded; not measured process peak.")


def study(**kwargs):
    native,meta=capture_reads(**kwargs)
    start=time.perf_counter()
    output=analyze(native.numpy())
    output["analysis_seconds"]=time.perf_counter()-start
    return dict(status="TINY_NATIVE_RANK_BUDGET_DIAGNOSTIC",capture=meta,
        analysis=output,g3_capacity_claimed=False,release_permitted=False,
        semantic_generalization_claimed=False,production_speed_claimed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=19)
    args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(study(seed=args.seed),sort_keys=True,allow_nan=False))

"""Wave31 read-only identity audit for native sparse VSA sensory codes.

Actual-path audit and forced-unresolved stress scope are intentionally separate.
No vocabulary exclusions, weights, architecture, model state or live decoding
are changed. Exact token registry and tokenizer/seed provenance are caller data.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import math
import time


def _signature(bins, *, width):
    """Match dense binary scatter semantics, not ordering of active indices."""
    rows=bins.tolist()
    sig=tuple(tuple(sorted(set(int(x) for x in row))) for row in rows)
    if any(not row or any(x<0 or x>=width for x in row) for row in sig):
        raise ValueError("invalid active bins")
    return sig


def _summarize(table, n, max_examples):
    groups=sorted((ids for ids in table.values() if len(ids)>1),
                  key=lambda ids:(-len(ids),ids))
    # Uniform single-label isolated-code test; not a natural language metric.
    return {"codes":n,"distinct_codes":len(table),"collision_groups":len(groups),
            "aliased_ids":sum(map(len,groups)),
            "lost_distinct_identities":n-len(table),
            "largest_group":max(map(len,groups),default=1) if n else 0,
            "uniform_isolated_top1_ceiling":len(table)/n if n else None,
            "uniform_isolated_nll_floor":sum(len(g)*math.log(len(g)) for g in groups)/n if n else None,
            "examples":groups[:max_examples]}


def audit_native_codes(encoder, token_ids, *, force_unresolved=False, max_examples=20,
                       max_codes=100_000):
    """Use actual native encoder bin methods. No new encoder state, no model.

    Caller must exclusively pause a real encoder and supply a pinned exact
    registered-ID list if claiming registry coverage. For public-reference
    construction, report only that reference seed and tokenizer identity.
    """
    ids=tuple(token_ids)
    if (type(force_unresolved) is not bool or type(max_examples) is not int or
            not 0<=max_examples<=1000 or type(max_codes) is not int or max_codes<1 or
            not ids or len(ids)>max_codes or len(set(ids))!=len(ids) or
            any(type(t) is not int or t<0 for t in ids)):
        raise ValueError("bounded unique nonnegative native token ID list required")
    if min(ids)<encoder.n_base and force_unresolved:
        raise ValueError("forced unresolved stress is restricted to non-base IDs")
    # Reject cycles before calling native decompose_to_base_tokens, which
    # assumes a valid BPE merge DAG. No assumptions about numerical ID order.
    children=encoder.bpe_children
    state={}
    def visit(t):
        if t<encoder.n_base or t not in children:return
        mark=state.get(t,0)
        if mark==1:raise ValueError("cyclic BPE graph")
        if mark==2:return
        state[t]=1
        left,right=children[t]
        visit(left);visit(right)
        state[t]=2
    if not force_unresolved:
        try:
            for t in ids:visit(t)
        except RecursionError as exc:
            raise ValueError("BPE graph exceeds diagnostic depth") from exc
    t0=time.perf_counter()
    raw=defaultdict(list);pool=defaultdict(list);fallback_table=defaultdict(list)
    fallback_ids=[]
    tag=encoder._fallback_tag_bins()
    for t in sorted(ids):
        if not force_unresolved and t not in encoder.id_to_token:
            raise ValueError("ID absent from declared reference vocabulary")
        fallback=force_unresolved or (t>=encoder.n_base and any(
            x>=encoder.n_base for x in encoder.decompose_to_base_tokens(t)))
        bins=(encoder._unresolved_token_bins(t,fallback_tag=tag) if force_unresolved
              else encoder._token_bins(t,fallback_tag=tag))
        if tuple(bins.shape)!=(encoder.n_modules,encoder.active_per_module):
            raise ValueError("unexpected native bin geometry")
        sig=_signature(bins,width=encoder.bins_per_module)
        if any(len(row)!=encoder.active_per_module for row in sig):
            raise ValueError("native output violates fixed activity count")
        # Initializer pools each sparse module along shared coordinates.
        # All rows have the same total count; normalized vectors are equal
        # iff their integer count histograms are equal (in exact arithmetic).
        h=tuple(sorted(Counter(v for row in sig for v in row).items()))
        raw[sig].append(t);pool[h].append(t)
        if fallback:
            fallback_ids.append(t);fallback_table[sig].append(t)
    return {"scope":"forced_unresolved_stress_only" if force_unresolved else "actual_BPE_path_for_declared_ids",
            "ids_count":len(ids),"fallback_count":len(fallback_ids),
            "fallback_id_examples":fallback_ids[:max_examples],
            "fallback_raw":_summarize(fallback_table,len(fallback_ids),max_examples),
            "all_raw_sdr":_summarize(raw,len(ids),max_examples),
            "pooled_initializer_histograms":_summarize(pool,len(ids),max_examples),
            "seconds":time.perf_counter()-t0,"no_live_state_modified":True,
            "G3_registry_claimed":False,"generation_claimed":False}



def exact_feature_equivalence_ceiling(reads, target_ids, eventful, *,
                                      unambiguous_targets_declared=False):
    """Empirical feature-only discrimination ceiling; no learned readout.

    Supply actual POST-AXIS decoder features with their native dtype, not
    a lossy sketch or approximate trace. The caller must attest independent
    unambiguous next-token supervision and exact common readout protocol.
    The grouping is exact numerical equality (signed zero canonicalized).
    """
    import torch
    if unambiguous_targets_declared is not True:
        raise ValueError("unambiguous independently supplied labels required")
    if (not torch.is_tensor(reads) or reads.ndim!=2 or reads.shape[1]<1 or
            reads.dtype not in (torch.float32,torch.float64) or
            not bool(torch.isfinite(reads).all()) or
            not torch.is_tensor(target_ids) or target_ids.dtype!=torch.long or
            target_ids.shape!=(len(reads),) or bool((target_ids<0).any()) or
            not torch.is_tensor(eventful) or eventful.dtype!=torch.bool or
            eventful.shape!=(len(reads),) or
            target_ids.device!=reads.device or eventful.device!=reads.device or
            reads.numel()>16_777_216):
        raise ValueError("bounded finite native feature/label/event tensors required")
    x=reads[eventful].detach().cpu().contiguous().clone()
    x[x==0]=0. # signed zero is numerically equal, not separate semantics
    y=target_ids[eventful].detach().cpu().tolist()
    groups=defaultdict(Counter)
    for row,t in zip(x.numpy(),y):
        groups[row.tobytes()][t]+=1
    n=len(y)
    top=sum(max(c.values()) for c in groups.values())
    entropy_sum=sum(-k*math.log(k/sum(c.values()))
                    for c in groups.values() for k in c.values())
    conflicted=[c for c in groups.values() if len(c)>1]
    return {"eventful_positions":n,"eventless_positions":len(reads)-n,
            "unique_feature_classes":len(groups),"conflicting_classes":len(conflicted),
            "positions_in_conflicting_classes":sum(sum(c.values()) for c in conflicted),
            "feature_only_top1_ceiling":top/n if n else None,
            "feature_only_nll_floor":entropy_sum/n if n else None,
            "sufficiency_claimed":False,"generation_claimed":False}


def role_binding_rank_ceiling(support_nonzero, *, modules=8, bins=256,
                              eventful=True, normalized=True):
    """Rank bound for *only* optional fixed-support role-binding block.

    The native full decoder and Cortex/Mesh trajectory contain other
    information. This bound is local to role pooling with fixed Mesh support.
    """
    if (type(modules) is not int or modules<1 or type(bins) is not int or bins<1 or
            type(support_nonzero) is not int or not 0<=support_nonzero<=bins or
            type(eventful) is not bool or type(normalized) is not bool):
        raise ValueError("invalid declared role geometry")
    s=support_nonzero if eventful else 0
    rank=max(0,s-int(normalized and s>0))
    return {"raw_role_dimensions":modules*bins,"module_pooling_rank":bins,
            "module_pooling_nullity":(modules-1)*bins,
            "fixed_support_rank":s,"local_binding_jacobian_rank_upper_bound":rank,
            "other_native_features_included":False,"scope":"optional_role_block_only"}


def unrank_fixed_weight(rank, width, active):
    """Research-only colex combinadic bijection into sorted k-of-M subsets."""
    if (type(width) is not int or type(active) is not int or
            not 0<active<width or type(rank) is not int or
            not 0<=rank<math.comb(width,active)):
        raise ValueError("rank outside fixed-weight code space")
    selected=[];hi=width-1
    for i in range(active,0,-1):
        lo=i-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if math.comb(mid,i)<=rank:lo=mid
            else:hi=mid-1
        selected.append(lo);rank-=math.comb(lo,i);hi=lo-1
    return tuple(reversed(selected))


def candidate_combinadic_code(tid, *, width=256, active=5):
    """One hypothetical injective module; not native architecture/encoder."""
    capacity=math.comb(width,active)
    if type(tid) is not int or not 0<=tid<capacity:
        raise ValueError("ID outside proposed code-space capacity")
    a=2654435761 % capacity
    while math.gcd(a,capacity)!=1:a=(a+1)%capacity
    b=1234567 % capacity
    return unrank_fixed_weight((a*tid+b)%capacity,width,active)


def main():
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.evaluation.gates import compute_tokenizer_sha256
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab",type=Path,required=True)
    ap.add_argument("--merges",type=Path,required=True)
    ap.add_argument("--seed",type=int,required=True,help="declared reference seed, not recovered G3")
    ap.add_argument("--scope",choices=("actual","forced","both"),default="actual")
    args=ap.parse_args()
    e=CompositionalVSABPEEncoder(str(args.vocab),str(args.merges),seed=args.seed)
    ids=sorted(e.id_to_token)
    out={"scope":"new separate CPU reference encoder; not a checkpoint",
         "seed":args.seed,
         "vocab_sha256":hashlib.sha256(args.vocab.read_bytes()).hexdigest(),
         "merges_sha256":hashlib.sha256(args.merges.read_bytes()).hexdigest(),
         "tokenizer_sha256":compute_tokenizer_sha256(args.vocab,args.merges),
         "facts":{}}
    if args.scope in ("actual","both"):
        out["facts"]["actual"]=audit_native_codes(e,ids)
    if args.scope in ("forced","both"):
        out["facts"]["forced"]=audit_native_codes(e,[t for t in ids if t>=e.n_base],
                                                   force_unresolved=True)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":main()

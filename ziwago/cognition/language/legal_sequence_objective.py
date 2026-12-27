"""External F0 legal complete-sequence likelihood on fixed observed prefixes.

No live inference, token pruning or automatic native capture. All conditional
rows must be independently captured on their exact prefix, with one common
anchor and protocol. Canonical capture alone is insufficient for alternatives.
"""
from __future__ import annotations

import torch

from .sll_bulk_objective import _merge_centered_partition


class _EdgeLogProbability(torch.autograd.Function):
    """Bounded full-normalizer probability for several unique outgoing edges."""
    @staticmethod
    def forward(ctx,x,w,edge_rows,edge_cols,row_edges,chunk,tile_offsets):
        dtype=torch.float64 if x.dtype==torch.float64 or w.dtype==torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type,enabled=False):
            xf=x.to(dtype)
            maximum=xf.new_full((len(x),),-torch.inf);logz=maximum.clone()
            selected=xf.new_zeros(edge_cols.shape)
            finite=torch.ones((),dtype=torch.bool,device=x.device)
            for tile,i in enumerate(range(0,w.shape[1],chunk)):
                j=min(i+chunk,w.shape[1]);z=xf@w[:,i:j].to(dtype)
                finite=finite & torch.isfinite(z).all()
                maximum,logz=_merge_centered_partition(maximum,logz,z)
                lo,hi=tile_offsets[tile:tile+2]
                if lo<hi:
                    selected[lo:hi]=z[edge_rows[lo:hi],edge_cols[lo:hi]-i]
            lp=(selected-maximum[edge_rows])-logz[edge_rows]
            if not bool(finite & torch.isfinite(lp).all()):
                raise ValueError("Nonfinite logits or unrepresentable legal edge probability")
        ctx.save_for_backward(x,w,edge_rows,edge_cols,row_edges,maximum,logz)
        ctx.chunk=chunk;ctx.tile_offsets=tile_offsets
        return lp

    @staticmethod
    def backward(ctx,grad):
        x,w,er,ec,row_edges,maximum,logz=ctx.saved_tensors
        dtype=maximum.dtype
        with torch.autocast(device_type=x.device.type,enabled=False):
            xf=x.to(dtype);g=grad.to(dtype)
            total=torch.where(row_edges>=0,g[row_edges.clamp_min(0)],0).sum(-1)
            gx=torch.zeros_like(xf) if ctx.needs_input_grad[0] else None
            gw=torch.empty_like(w) if ctx.needs_input_grad[1] else None
            for tile,i in enumerate(range(0,w.shape[1],ctx.chunk)):
                j=min(i+ctx.chunk,w.shape[1]);wc=w[:,i:j].to(dtype);z=xf@wc
                d=-((z-maximum[:,None])-logz[:,None]).exp_()*total[:,None]
                # Each (prefix row, token column) is unique by construction.
                # No atomic duplicate-index accumulation of edge coefficients.
                lo,hi=ctx.tile_offsets[tile:tile+2]
                if lo<hi:
                    d[er[lo:hi],ec[lo:hi]-i]+=g[lo:hi]
                if gx is not None:gx.add_(d@wc.T)
                if gw is not None:gw[:,i:j]=(xf.T@d).to(w.dtype)
        return None if gx is None else gx.to(x.dtype),gw,None,None,None,None,None


def legal_sequence_nll(read,weight,*,prefixes,answers,eos_column,eventful,
                       anchor_sha256,protocol_sha256,declared_complete=False,chunk=4096):
    """Return -log sum of probabilities of distinct complete legal answers.

    Input prefixes and answer sequences use exact decoder *column indices*
    (not raw token IDs) and exclude EOS. Prefix row order explicitly matches
    read, after native decoder axis. All rows must be genuine event decisions
    with exact same fresh prompt/anchor/protocol for each matching prefix.
    Prefix sharing makes probabilities consistent across alternatives and
    prevents repeated inclusion of a common prefix normalizer. This is a fixed
    teacher-prefix external objective, not free-generation/transfer evidence.
    """
    if declared_complete is not True:
        raise ValueError("Complete independently adjudicated answer set required")
    for sha in (anchor_sha256,protocol_sha256):
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Explicit anchor and capture protocol hashes required")
    if (not torch.is_tensor(read) or not torch.is_tensor(weight) or read.ndim!=2 or weight.ndim!=2
            or not read.is_floating_point() or not weight.is_floating_point()
            or read.shape[1]!=weight.shape[0] or not read.shape[1] or not 1<=len(read)<=4096
            or weight.shape[1]<2 or read.device!=weight.device
            or not bool(torch.isfinite(read).all() and torch.isfinite(weight).all())
            or not torch.is_tensor(eventful) or eventful.dtype!=torch.bool
            or eventful.device!=read.device or eventful.shape!=(len(read),) or not bool(eventful.all())
            or type(eos_column) is not int or not 0<=eos_column<weight.shape[1]
            or type(chunk) is not int or not 1<=chunk<=65536):
        raise ValueError("Valid finite decoder geometry and genuine eventful rows required")
    prefixes=tuple(prefixes);answers=tuple(answers)
    def valid(seq,nonempty):
        return (isinstance(seq,tuple) and (bool(seq) or not nonempty) and len(seq)<=512 and
                all(type(c) is int and 0<=c<weight.shape[1] and c!=eos_column for c in seq))
    if (len(prefixes)!=len(read) or not 1<=len(answers)<=128 or
            any(not valid(a,True) for a in answers) or any(not valid(p,False) for p in prefixes) or
            len(set(prefixes))!=len(prefixes) or len(set(answers))!=len(answers)):
        raise ValueError("Unique native-column prefixes and complete EOS-free alternatives required")
    required=set()
    edges=set()
    paths=[]
    for answer in answers:
        path=[]
        for i,col in enumerate(answer+(eos_column,)):
            prefix=answer[:i];required.add(prefix)
            edge=(prefix,col);edges.add(edge);path.append(edge)
        paths.append(path)
    if required!=set(prefixes) or len(edges)>8192:
        raise ValueError("Exact complete shared-prefix observations required, without extra rows")
    pmap={p:i for i,p in enumerate(prefixes)}
    # Group on host using already-known Python edge IDs. Fixed tile ranges
    # avoid scanning all edges/boolean nonzero on each device vocabulary chunk.
    # Within each prefix, token-column order is unchanged, so the sum of
    # that row's upstream edge gradients has the same reduction order.
    ordered=sorted(edges,key=lambda edge:(edge[1]//chunk,pmap[edge[0]],edge[1]))
    emap={e:i for i,e in enumerate(ordered)}
    tile_counts=[0]*((weight.shape[1]+chunk-1)//chunk)
    for _,col in ordered:tile_counts[col//chunk]+=1
    tile_offsets=[0]
    for count in tile_counts:tile_offsets.append(tile_offsets[-1]+count)
    tile_offsets=tuple(tile_offsets)
    er=torch.tensor([pmap[e[0]] for e in ordered],dtype=torch.long,device=read.device)
    ec=torch.tensor([e[1] for e in ordered],dtype=torch.long,device=read.device)
    per_row=[[] for _ in prefixes]
    for i,e in enumerate(ordered):per_row[pmap[e[0]]].append(i)
    width=max(map(len,per_row))
    row_edges=torch.tensor([r+[-1]*(width-len(r)) for r in per_row],
                           dtype=torch.long,device=read.device)
    lp=_EdgeLogProbability.apply(read,weight,er,ec,row_edges,chunk,tile_offsets)
    if len(paths)==1:
        # A single complete answer has no posterior branch competition.
        logmass=lp[[emap[e] for e in paths[0]]].sum()
    else:
        # Bottom-up trie log mass, not a sum of completed path scores.
        # A rare shared prefix may be ~-1e20 while suffix log probabilities
        # differ by O(1). Adding them before normalization invents ties.
        by_depth={}
        for prefix in prefixes:by_depth.setdefault(len(prefix),[]).append(prefix)
        next_values=None
        next_map={}
        for depth in sorted(by_depth,reverse=True):
            group=by_depth[depth]
            group_rows=[pmap[p] for p in group]
            edge_index=row_edges[group_rows]
            valid=edge_index>=0
            edges_lp=lp[edge_index.clamp_min(0)].masked_fill(~valid,-torch.inf)
            # Even distinct outgoing legal edges can share a huge offset.
            # Remove it BEFORE adding their suffixes.
            edge_center=edges_lp.max(-1).values.detach()
            combined=edges_lp-edge_center[:,None]
            if next_values is not None:
                children=[]
                for prefix,row in zip(group,group_rows):
                    ids=[]
                    for e in per_row[row]:
                        col=ordered[e][1]
                        ids.append(-1 if col==eos_column else next_map[prefix+(col,)])
                    children.append(ids+[-1]*(width-len(ids)))
                child_index=torch.tensor(children,dtype=torch.long,device=read.device)
                suffix=torch.where(child_index>=0,next_values[child_index.clamp_min(0)],0.)
                combined=combined+suffix
            # Keep responsibilities normalized even if the absolute result
            # cannot represent the small log partition correction.
            local_center=combined.max(-1).values.detach()
            next_values=edge_center+(local_center+torch.logsumexp(combined-local_center[:,None],dim=-1))
            next_map={p:i for i,p in enumerate(group)}
        logmass=next_values[next_map[()]]
    if not bool(torch.isfinite(logmass)) or float(logmass.detach())>1e-5:
        raise ValueError("Invalid complete-answer probability mass")
    return -logmass

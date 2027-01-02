"""R26 exact fused signed-nominal group setup; same actual patterns."""
from __future__ import annotations
import numpy as np
from .joint_signed_group import JointSummary,JointBlock,patterns_for,pattern_metadata_bytes
from .request_pattern_inventory import RequestInventorySession
from .repeated_interaction import U64,_ids
from .orthogonal_anchor import up
from .role_screen import _gamma,_frozen_typed

def audited_joint_build_operation_bytes(rows,groups,blocks,patterns,*,fused):
    """Conservative explicit high-level read/write pass proxy, not bus bytes.

    Matched reference/fused bookkeeping counts array passes, temporary
    writes, reductions, matrix input and output, outward correction,
    compact encoding and retained copying. Does not claim per-MAC
    memory traffic; MAC dimensions reported separately.
    """
    if not patterns:return 0
    n,g,b,p=map(int,(rows,groups,blocks,patterns))
    # Reference per-row/block operations: norm product8 + cast12 +
    # validity17 + raw cast12 + where17 + divide24 + lo/hi32 +
    # signed clips48 + abs/extrema56 + ratio operations69 +
    # reduction input17 =312 bytes.
    # Fused: norm8+cast12+valid17+invert2+invalid9+rawcast12+
    # divide24+clip16+abs16+nextafter16+reduce8+den reuse12+
    # invalid9+divide24+nextafter16+reduce8+valid reduce1 =210.
    block= (210 if fused else 312)*n*b+51*g*b
    # Reference row assembly and matmul input48B/row/block versus
    # fused direct row fill already in clip, input read8.
    row=(8 if fused else 48)*n*b
    incidence=(16 if fused else 32)*b*p
    output=16*n*p+8*g+76*g*p
    return block+row+incidence+output

def build_fused_signed_summary(blocks,starts,ends,full,requested_patterns=None):
    """One nominal stock quotient per source block, exact outward signed max."""
    starts=np.asarray(starts,dtype=np.int64);ends=np.asarray(ends,dtype=np.int64)
    active=tuple(i for i in blocks if i<3)
    if requested_patterns is None:patterns=patterns_for(active,full)
    else:
        patterns=tuple(requested_patterns)
        if len(patterns)>94 or len(set(patterns))!=len(patterns):raise ValueError('unsupported explicit joint pattern inventory')
        for ids,signs in patterns:
            roles=tuple(i for i in ids if i<3);wanted,_=_ids(roles)
            if not roles or not set(roles)<=set(active)or tuple(sorted(wanted))!=ids or len(ids)!=len(signs)or any(s not in (-1,1)for s in signs):raise ValueError('unsupported explicit joint pattern')
    if not len(starts):
        if blocks or len(ends):raise ValueError('invalid empty source-summary scope')
        return JointSummary({}, {},0,0)
    if starts.shape!=ends.shape or starts[0]!=0 or np.any(starts[1:]!=ends[:-1])or np.any(ends<=starts):raise ValueError('joint groups must cover contiguous authorized anchor')
    if not patterns:return JointSummary({}, {},0,0)
    ids=tuple(sorted({i for k in patterns for i in k[0]}));col={i:j for j,i in enumerate(ids)}
    n=int(ends[-1]);meta={};row=np.empty((n,len(ids)),np.float64)
    for j,i in enumerate(ids):
        b=blocks[i]
        if len(b.raw_dot32)!=n:raise ValueError('joint source scope mismatch')
        den32=b.query_norm32*b.norm32
        if den32.dtype!=np.float32 or not np.isfinite(den32).all():raise ValueError('unsafe stock anchor norm product')
        den=den32.astype(np.float64);valid=(den>1e-12)&(b.norm32>0);invalid=~valid
        den[invalid]=1.
        x=b.raw_dot32.astype(np.float64);np.divide(x,den,out=x)
        # One nominal clipped quotient. Odd/nonexpansive clipping plus
        # uniform FP64 division margin covers both later signs.
        np.clip(x,-1.,1.,out=row[:,j])
        np.abs(x,out=x);np.nextafter(x,np.inf,out=x);xb=np.maximum.reduceat(x,starts)
        # Reuse quotient and denominator work arrays for source ratio.
        den[:]=b.norm32;den[invalid]=1.
        np.divide(b.norm64,den,out=x);np.nextafter(x,np.inf,out=x);rb=np.maximum.reduceat(x,starts);vb=np.logical_and.reduceat(valid,starts)
        if not np.isfinite(rb).all()or not np.isfinite(xb).all():raise ValueError('unsafe fused source ratio')
        meta[i]=JointBlock(_frozen_typed(rb,np.float64),_frozen_typed(xb,np.float64),_frozen_typed(vb,np.bool_))
    inc=np.zeros((len(ids),len(patterns)),np.float64)
    for j,key in enumerate(patterns):
        for i,sgn in zip(*key):inc[col[i],j]=sgn
    score=row@inc
    if score.dtype!=np.float64 or score.shape!=(n,len(patterns)):raise ValueError('unsupported signed accumulation backend')
    vmax=np.maximum.reduceat(score,starts,axis=0)
    # |clip(fl64(x))-clip(x)| <= 4u64 for literal finite stock
    # quotient with valid denominator (no FP64 underflow except zero).
    # All signed incidence values exact; at most len(ids) terms <=1;
    # uniform FP64 matmul accumulation gamma and clipping margin.
    bcount=len(ids);g=float(up(_gamma(2*bcount+4,U64)))
    err=float(up(float(up(g*bcount))+float(up(4*U64*bcount))+16*U64))
    vmax=up(vmax+err);encoded=np.nextafter(vmax.astype(np.float32),np.float32(np.inf))
    if not np.isfinite(encoded).all():raise ValueError('unsafe fused joint pattern envelope')
    values={k:_frozen_typed(encoded[:,j],np.float32)for j,k in enumerate(patterns)}
    # Prior R24 logical style: 160B/row/block minus three removed
    # FP64 interval/temp read+write arrays (48B); direct row fill
    # eliminates column stack assembly. Matched audited operation
    # proxy available separately for old/fused full pass bookkeeping.
    legacy=n*bcount*112+len(starts)*bcount*24+row.nbytes+2*inc.nbytes+2*score.nbytes+starts.nbytes+5*vmax.nbytes+2*encoded.nbytes
    return JointSummary(values,meta,legacy,n*bcount*len(patterns))

class FusedRequestInventorySession(RequestInventorySession):
    """Only replaces setup kernel; actual inventory/fallback/scorer unchanged."""
    def _build_joint(self,blocks,starts,ends,keys):
        return build_fused_signed_summary(blocks,starts,ends,self.full_patterns,keys)

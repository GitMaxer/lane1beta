"""M441: exact changed-module WTA kernel, no dense SDR reconstruction.
Uses M440's pinned native window addresses, existing 16-cell score algebra
and same torch topk. Any cutoff tie is sent back to canonical native encoder
for exact tie behavior. Scope detached CPU source refresh only.
"""
from dataclasses import dataclass
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h
from .incremental_hmt_tail_refresh import TailRefreshIndex,static_pin,_cells,_tail
from .hmt_prefix_composer import generation
from .harmonic_sparse_postings import _freeze
@dataclass(frozen=True)
class DirectTailReceipt:
    affected_module_windows:int
    tied_windows:int
    native_fallback_keys:int
    actual_changed_address_rows:int
    source_before:tuple
    source_after:tuple
    execution_permitted:bool=False

def refresh_direct(index,enc,*,expected_source):
    if type(index)is not TailRefreshIndex or expected_source!=index.source or static_pin(enc)!=index.static:raise ValueError('exact current source metadata required')
    newsource=generation(enc);rng=torch.random.get_rng_state().clone();raw=np.ascontiguousarray(enc.hashed_sdr.micro_weights.detach().cpu().numpy());changed=raw.view(np.uint32).ravel()!=index.weights.view(np.uint32).ravel();cells=index.cells if index.cells is not None else _cells(enc.hashed_sdr,index.keys);affected=changed[cells].any(axis=-1);row,mod=np.nonzero(affected)
    # Old exact native tails already validated against all key rows at prepare.
    uniq,first=np.unique(index.inverse,return_index=True)
    if not np.array_equal(uniq,np.arange(len(index.keys))):raise ValueError('invalid prepared tail inventory')
    tails=index.table.bins[index.rows[first],5:,:].copy()
    tied=[]
    # bounded per-window score gather; no [batch,2048] dense SDR
    for start in range(0,len(row),8192):
        rr,mm=row[start:start+8192],mod[start:start+8192];local=cells[rr,mm].astype(np.int64);ix=torch.from_numpy(local);vals=enc.hashed_sdr.micro_weights.reshape(-1)[ix];values,indices=vals.topk(5,dim=-1);members=torch.zeros_like(vals,dtype=torch.bool).scatter_(1,indices,True)
        # If any losing score equals the minimum winner, native tie choice is
        # not assumed to be layout invariant. Fall back for this key.
        tie=(vals.masked_fill(members,-torch.inf).max(-1).values==values.min(-1).values).detach().cpu().numpy();winners=np.take_along_axis(local,indices.detach().cpu().numpy(),axis=1)//enc.hashed_sdr.d_micro%256;tails[rr,mm]=np.sort(winners,axis=-1).astype(np.uint8);tied.extend(map(int,rr[tie]))
    fallback=np.unique(np.asarray(tied,dtype=np.int64))
    if len(fallback):tails[fallback]=_tail(enc.hashed_sdr,index.keys[fallback])
    B=index.table.bins.copy();C=index.table.coordinates.copy();newtail=tails[index.inverse];changed_rows=np.any(newtail!=B[index.rows,5:,:],axis=(1,2));actual=index.rows[changed_rows];B[actual,5:,:]=newtail[changed_rows];C[actual]=h.encode(B[actual],dtype=C.dtype)
    if generation(enc)!=newsource or static_pin(enc)!=index.static or not torch.equal(rng,torch.random.get_rng_state()):raise ValueError('source changed during direct refresh')
    return h.NativeMicrozoneTable(index.table.token_ids,_freeze(B),_freeze(C)),DirectTailReceipt(len(row),len(tied),len(fallback),len(actual),index.source,newsource)

def refresh_auto(index,enc,*,expected_source):
    """Use canonical native-tail path for strongly quantized/tied source.
    Heuristic chooses computational method, never answer content.
    Both paths have exact source validation and canonical tie handling.
    """
    if type(index)is not TailRefreshIndex or expected_source!=index.source or static_pin(enc)!=index.static:raise ValueError('exact static source required')
    a=enc.hashed_sdr.micro_weights[5:].detach().cpu().contiguous().numpy();ratio=float(len(np.unique(a)))/a.size
    if ratio<.125:
        table,receipt=index.refresh(enc,expected_source=expected_source);return table,dict(mode='canonical_native_dense_tail',unique_ratio=ratio,changed_address_rows=receipt.changed_address_rows)
    table,receipt=refresh_direct(index,enc,expected_source=expected_source);return table,dict(mode='direct_module_wta',unique_ratio=ratio,changed_address_rows=receipt.actual_changed_address_rows)

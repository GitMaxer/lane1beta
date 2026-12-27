"""Lossless compact storage of existing LocalProjector sufficient statistics.

Persistent storage keeps Gram and only observed-token cross-product columns,
counts and receipt identities; no old feature/response rows. At the existing
solver boundary it reconstructs the exact dense state, so this is not yet a
peak-VRAM or runtime arithmetic optimization. No owner writes.
"""
from __future__ import annotations
import re
import math
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture,TRAIN_SPLITS,feature_coordinates

_SCHEMA='ziwago.research.compact_projector.v3'
_SHA=re.compile(r'[0-9a-f]{64}')


def _capture_sha(c):
    return data_sha256({'case':c.case_id,'family':c.family_id,'split':c.split,
                        'prefill':c.prefill_sha256,'coordinates':c.coordinates_sha256,
                        'features':c.features,'targets':c.targets,
                        'observed_positions':c.observed_positions,'physical_ticks':c.physical_ticks,
                        'eventless_positions':c.eventless_positions})


def _bytes(state):
    return sum(t.numel()*t.element_size() for t in (state['gram'],state['cross_support'],
               state['counts_support'],state['active_columns']))


def _pack(fit,coordinates,used,active_receipts,capacity):
    native=fit.state_dict()
    if set(native)!={'ids','ridge','gram','cross','counts'}:
        raise ValueError('only unconditioned sufficient statistics can be compacted')
    active=torch.nonzero(native['counts']>0,as_tuple=False).flatten()
    absent=native['counts']==0
    if bool(native['cross'][:,absent].ne(0).any()):
        raise ValueError('unsupported column has nonzero sufficient statistic')
    return {'schema':_SCHEMA,'coordinates_sha256':coordinates,'ids':list(native['ids']),
            'ridge':native['ridge'],'gram':native['gram'],'active_columns':active.clone(),
            'cross_support':native['cross'][:,active].clone(),
            'counts_support':native['counts'][active].clone(),
            'used_receipts':tuple(used),'active_receipts':tuple(sorted(active_receipts)),
            'max_receipts':capacity}


def _validate_state(loop,state,expected,coordinates,capacity,ridge):
    if (not isinstance(expected,str) or not _SHA.fullmatch(expected) or not isinstance(state,dict)
            or set(state)!={'schema','coordinates_sha256','ids','ridge','gram','active_columns','cross_support',
                            'counts_support','used_receipts','active_receipts','max_receipts'}
            or state['schema']!=_SCHEMA or data_sha256(state)!=expected):
        raise ValueError('invalid or unpinned compact projector state')
    if (state['coordinates_sha256']!=coordinates or not isinstance(state['ids'],list)
            or any(type(t) is not int for t in state['ids']) or tuple(state['ids'])!=tuple(loop.token_ids)
            or type(state['max_receipts']) is not int or state['max_receipts']!=capacity
            or type(state['ridge']) not in (float,int) or state['ridge']!=ridge):
        raise ValueError('compact projector coordinate/budget binding mismatch')
    active,cross,counts,gram=(state[k] for k in ('active_columns','cross_support','counts_support','gram'))
    width=len(loop.w_projector);vocab=len(loop.token_ids)
    if (any(not isinstance(x,torch.Tensor) or x.device.type!='cpu' for x in (active,cross,counts,gram))
            or active.dtype!=torch.long or active.ndim!=1 or not len(active)
            or (active<0).any() or (active>=vocab).any() or not torch.equal(active,active.unique(sorted=True))
            or cross.shape!=(width,len(active)) or cross.dtype!=torch.float64
            or counts.shape!=(len(active),) or counts.dtype!=torch.long or (counts<=0).any()
            or gram.shape!=(width,width) or gram.dtype!=torch.float64
            or not torch.isfinite(cross).all() or not torch.isfinite(gram).all()
            or not torch.equal(gram,gram.T)):
        raise ValueError('invalid compact statistics payload')
    used=state['used_receipts']
    if (not isinstance(used,tuple) or len(used)>capacity
            or any(not isinstance(x,tuple) or len(x)!=3 or not isinstance(x[0],str) or not x[0]
                   or any(not isinstance(h,str) or not _SHA.fullmatch(h) for h in x[1:]) for x in used)
            or len({x[0] for x in used})!=len(used) or len({x[1] for x in used})!=len(used)):
        raise ValueError('invalid consumed training receipts')
    active_receipts=state['active_receipts']
    if (not isinstance(active_receipts,tuple) or not active_receipts or any(not isinstance(x,str) or not x for x in active_receipts)
            or tuple(sorted(set(active_receipts)))!=active_receipts
            or not set(active_receipts)<={x[0] for x in used}):
        raise ValueError('invalid active training receipt inventory')
    return active,cross,counts,gram,list(used),set(active_receipts)


def _restore(loop,state,expected,coordinates,capacity,ridge):
    active,cross,counts,gram,used,active_receipts=_validate_state(loop,state,expected,coordinates,capacity,ridge)
    dense_cross=torch.zeros(loop.d_features,len(loop.token_ids),dtype=torch.float64)
    dense_counts=torch.zeros(len(loop.token_ids),dtype=torch.long)
    dense_cross[:,active]=cross;dense_counts[active]=counts
    native={'ids':state['ids'],'ridge':state['ridge'],'gram':gram,'cross':dense_cross,'counts':dense_counts}
    return LocalProjector.resume(loop,native,pending=True),used,active_receipts


@torch.no_grad()
def advance_compact_projector(loop,captures,*,prior=None,expected_prior_sha256=None,ridge=.001,max_receipts=4096,retract=()):
    """Append or retract an exact independently retained training receipt.

    Retraction requires the original capture bytes, not a reconstructed label
    or caller-supplied delta. The ledger stores only its digest/identity.
    If output arithmetic drifts (e.g. asymmetric Gram or residual absent
    column), fail atomically rather than repairing unknown state.
    """
    if (type(max_receipts) is not int or max_receipts<1 or type(ridge) not in (float,int)
            or not math.isfinite(ridge) or ridge<=0 or (prior is None)!=(expected_prior_sha256 is None)):
        raise ValueError('invalid compact ledger arguments')
    coords=feature_coordinates(loop);vocab=tuple(loop.token_ids)
    if prior is None:
        fit=LocalProjector(loop.d_features,list(vocab),ridge=ridge);used=[];active_receipts=set()
    else:
        fit,used,active_receipts=_restore(loop,prior,expected_prior_sha256,coords,max_receipts,ridge)
    captures=tuple(captures);retract=tuple(retract)
    if not (captures or retract) or len(used)+len(captures)>max_receipts:
        raise ValueError('invalid receipt budget')
    if any(type(c) is not TrainingCapture or c.split not in TRAIN_SPLITS for c in captures+retract):
        raise ValueError('invalid training capture')
    if any(c.vocabulary!=vocab or c.coordinates_sha256!=coords for c in captures+retract):
        raise ValueError('training capture coordinate binding mismatch')
    for c in captures+retract:c.__post_init__()
    cases={r[0] for r in used};prefills={r[1] for r in used}
    by_case={r[0]:r for r in used}
    for c in retract:
        expected=(c.case_id,c.prefill_sha256,_capture_sha(c))
        if c.case_id not in active_receipts or by_case.get(c.case_id)!=expected:
            raise ValueError('unknown, altered or already retracted receipt')
        if len(c.features):fit.retract(c.features,c.targets.tolist())
        active_receipts.remove(c.case_id)
    for c in captures:
        if c.case_id in cases or c.prefill_sha256 in prefills:raise ValueError('training receipt already consumed')
        cases.add(c.case_id);prefills.add(c.prefill_sha256)
        fit.observe_batch(c.features,c.targets,torch.ones(len(c.targets),dtype=torch.bool))
        used.append((c.case_id,c.prefill_sha256,_capture_sha(c)))
        active_receipts.add(c.case_id)
    if not bool(fit.counts.any()):raise ValueError('no eventful observations')
    if not torch.equal(fit.gram,fit.gram.T):raise ValueError('retraction broke exact Gram symmetry')
    state=_pack(fit,coords,used,active_receipts,max_receipts)
    detached=type('DetachedCompactOwner',(),{})()
    detached.token_ids=list(vocab);detached.w_projector=loop.w_projector.detach().clone()
    fit.commit(detached,require_full_support=False)
    dense_bytes=sum(t.numel()*t.element_size() for t in (fit.gram,fit.cross,fit.counts))
    return {'candidate':detached.w_projector,'state':state,'state_sha256':data_sha256(state),
            'active_columns':len(state['active_columns']),'full_columns':len(vocab),
            'persistent_tensor_bytes':_bytes(state),'dense_tensor_bytes':dense_bytes,
            'receipt_count':len(used),'active_receipt_count':len(active_receipts),'peak_memory_reduction_claimed':False,
            'execution_permitted':False,'release_permitted':False}


@torch.no_grad()
def solve_compact_support(loop,state,*,expected_sha256,block_size=1024):
    """Fold absent token columns into one shared solution without dense cross.

    Ridge mean is sum(active cross)/full vocabulary size, not /support.
    This is the same mathematical full-vocabulary system as native
    LocalProjector.solve_support. Different summation/block arithmetic may
    change floating bits; compare after native dtype conversion.
    """
    if (not isinstance(state,dict) or type(block_size) is not int or block_size<1
            or type(state.get('max_receipts')) is not int or state['max_receipts']<1
            or type(state.get('ridge')) not in (int,float) or not math.isfinite(state['ridge']) or state['ridge']<=0):
        raise ValueError('invalid folded solve state or block budget')
    coords=feature_coordinates(loop)
    active,cross,counts,gram,_,_=_validate_state(
        loop,state,expected_sha256,coords,state['max_receipts'],state['ridge'])
    ridge=state['ridge']
    reg=gram.clone();reg.diagonal().add_(ridge)
    factor=torch.linalg.cholesky(reg)
    avg=cross.sum(dim=1,keepdim=True)/len(loop.token_ids)
    common=torch.cholesky_solve(-avg,factor).to(loop.w_projector)
    fitted=loop.w_projector.new_empty((loop.d_features,len(active)))
    for start in range(0,len(active),block_size):
        sl=slice(start,start+block_size)
        fitted[:,sl].copy_(torch.cholesky_solve(cross[:,sl]-avg,factor))
    if not bool(torch.isfinite(common).all() and torch.isfinite(fitted).all()):
        raise ValueError('nonfinite folded solve')
    return {'active_columns':active.clone(),'supported_weights':fitted,'common_absent_weight':common,
            'full_vocabulary_count':len(loop.token_ids),'coordinates_sha256':coords,
            'state_sha256':expected_sha256,'full_rhs_allocated':False,'execution_permitted':False}


def expand_compact_solution(loop,solution):
    """Stage full native W from the folded solution, never change the owner."""
    active=solution['active_columns'];fit=solution['supported_weights'];common=solution['common_absent_weight']
    if (solution['full_vocabulary_count']!=len(loop.token_ids) or solution.get('coordinates_sha256')!=feature_coordinates(loop)
            or active.dtype!=torch.long or active.ndim!=1 or not torch.equal(active,active.unique(sorted=True))
            or (active<0).any() or (active>=len(loop.token_ids)).any()
            or fit.shape!=(loop.d_features,len(active)) or common.shape!=(loop.d_features,1)
            or not torch.isfinite(fit).all() or not torch.isfinite(common).all()):
        raise ValueError('invalid folded solution geometry')
    result=common.to(loop.w_projector).expand(-1,len(loop.token_ids)).clone()
    result[:,active.to(result.device)]=fit.to(result)
    return result

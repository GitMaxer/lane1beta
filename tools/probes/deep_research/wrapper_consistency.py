"""Detached paired-context ridge on physical SLL features; never a decoder."""
from __future__ import annotations

import math
import torch

from ziwago.organism.trainer_handoff import data_sha256
from .compact_projector import _validate_state, _capture_sha, solve_compact_support, expand_compact_solution
from .native_continual import TrainingCapture, TRAIN_SPLITS, feature_coordinates
from .compositional import CompositionCase, OPS, N_ATOMS


def _check_bound(case, capture, used, active, coords, vocab):
    if (type(case) is not CompositionCase or type(capture) is not TrainingCapture
            or case.sequence.split not in TRAIN_SPLITS or capture.split != case.sequence.split
            or capture.case_id != case.sequence.case_id or capture.family_id != case.sequence.family_id
            or capture.coordinates_sha256 != coords or capture.vocabulary != vocab
            or capture.case_id not in active
            or used.get(capture.case_id) != (capture.case_id, capture.prefill_sha256, _capture_sha(capture))
            or capture.observed_positions != len(case.sequence.target_ids)):
        raise ValueError('unbound or inactive training observation')
    if (type(case.wrapper) is not int or not 0<=case.wrapper<7 or case.operation not in OPS
            or type(case.order) is not int or case.order not in (0,1)
            or not isinstance(case.pair,tuple) or len(case.pair)!=2
            or any(type(i) is not int for i in case.pair) or not 0<=case.pair[0]<case.pair[1]<N_ATOMS):
        raise ValueError('invalid semantic pair identity')
    i,j=case.pair if case.order==0 else case.pair[::-1]
    if case.sequence.prompt!=f'{case.operation} cue{i} cue{j} tag{case.wrapper}':
        raise ValueError('prompt does not match semantic pair identity')
    if not capture.eventless_positions and tuple(capture.targets.tolist()) != case.sequence.target_ids:
        raise ValueError('training position/target mismatch')


@torch.no_grad()
def propose_context_ridge(loop,state,*,expected_sha256,pairs,strength=1.0,block_size=1024,max_contrast_rows=100000):
    """Solve (G + ridge I + strength D^T D) W = centered C.

    Pairs are explicit same-intent teaching cases with distinct wrappers,
    bound to active compact receipts. Only fully eventful aligned sequences
    contribute; eventless pairs are counted, not filled or reindexed. The
    original ledger/digest is untouched. No label enters D or inference.
    """
    if (type(strength) not in (int,float) or not math.isfinite(strength) or strength<0
            or type(block_size) is not int or block_size<1
            or type(max_contrast_rows) is not int or max_contrast_rows<1 or not isinstance(state,dict)
            or type(state.get('ridge')) not in (int,float) or not math.isfinite(state['ridge']) or state['ridge']<=0
            or type(state.get('max_receipts')) is not int or state['max_receipts']<1):
        raise ValueError('invalid consistency solve arguments')
    coords=feature_coordinates(loop);vocab=tuple(loop.token_ids)
    active_cols,cross,counts,gram,used_rows,active=_validate_state(
        loop,state,expected_sha256,coords,state['max_receipts'],state['ridge'])
    used={r[0]:r for r in used_rows}
    diffs=[];seen=set();pair_count=0;skipped=0;keys=set();pair_receipts=[];rows=0
    for a,ca,b,cb in pairs:
        _check_bound(a,ca,used,active,coords,vocab);_check_bound(b,cb,used,active,coords,vocab)
        ka=(a.pair,a.order,a.operation);kb=(b.pair,b.order,b.operation)
        pa=a.sequence.prompt.split();pb=b.sequence.prompt.split()
        if (ka!=kb or ka in keys or a.wrapper==b.wrapper or pa[:-1]!=pb[:-1] or pa[-1]==pb[-1]
                or a.sequence.target_ids!=b.sequence.target_ids or ca.split!=cb.split
                or ca.case_id==cb.case_id or {ca.case_id,cb.case_id}&seen):
            raise ValueError('invalid, reused or non-equivalent wrapper pair')
        seen.update((ca.case_id,cb.case_id));keys.add(ka);pair_count+=1
        pair_receipts.append((used[ca.case_id],used[cb.case_id]))
        if ca.eventless_positions or cb.eventless_positions:
            skipped+=1;continue
        if ca.features.shape!=cb.features.shape or len(ca.features)!=ca.observed_positions:
            raise ValueError('unaligned physical positions')
        rows+=len(ca.features)
        if rows>max_contrast_rows:raise ValueError('contrast row budget exceeded')
        diffs.append(ca.features.double()-cb.features.double())
    if not diffs:
        raise ValueError('no fully aligned active contrast rows')
    d=torch.cat(diffs,dim=0)
    penalty=d.T@d
    if not torch.isfinite(penalty).all() or not torch.equal(penalty,penalty.T):
        raise ValueError('invalid contrast Gram')
    ordinary=expand_compact_solution(loop,solve_compact_support(loop,state,expected_sha256=expected_sha256))
    if strength==0:
        candidate=ordinary
    else:
        normal=gram+float(strength)*penalty
        normal.diagonal().add_(state['ridge'])
        factor=torch.linalg.cholesky(normal)
        avg=cross.sum(dim=1,keepdim=True)/len(vocab)
        common=torch.cholesky_solve(-avg,factor).to(loop.w_projector)
        supported=loop.w_projector.new_empty((loop.d_features,len(active_cols)))
        for start in range(0,len(active_cols),block_size):
            sl=slice(start,start+block_size)
            supported[:,sl].copy_(torch.cholesky_solve(cross[:,sl]-avg,factor))
        candidate=expand_compact_solution(loop,dict(active_columns=active_cols,supported_weights=supported,
            common_absent_weight=common,full_vocabulary_count=len(vocab),coordinates_sha256=coords))
    if data_sha256(state)!=expected_sha256 or not torch.isfinite(candidate).all():
        raise RuntimeError('ordinary ledger changed or invalid candidate')
    def energy(w):
        total=0.0
        for start in range(0,len(vocab),block_size):
            block=w[:,start:start+block_size].detach().double().cpu()
            total+=float((d@block).square().sum())
        return total/len(d)
    return dict(candidate=candidate,contrast_pairs=pair_count,eventless_pairs=skipped,contrast_rows=len(d),
                contrast_gram_sha256=data_sha256(penalty),contrast_receipts_sha256=data_sha256(tuple(pair_receipts)),
                contrast_tensor_bytes=penalty.numel()*penalty.element_size(),contrast_trace=float(penalty.trace()),
                native_gram_trace=float(gram.trace()),strength=float(strength),ordinary_mean_logit_gap_sq=energy(ordinary),
                candidate_mean_logit_gap_sq=energy(candidate),state_sha256=expected_sha256,
                full_rhs_allocated=False,release_permitted=False)

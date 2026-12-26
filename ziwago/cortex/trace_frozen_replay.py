"""F0: external decoder-only optimization on caller-captured native traces.

Not a capture engine. A content digest establishes identity, not chronology,
causality or independent observation. The caller must capture actual features
*before* role replacement/population normalization, the resulting native
post-role features and grounded physical Mesh evidence, on exact-anchor
disposable branches. No native ticks or learning are executed by this solver.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import time

import torch

from ziwago.cognition.language.trace_role_geometry import (
    RoleTraceBatch, apply_native_role_gate,
    raw_scaled_metrics, projector_tangent_step,
)
from ziwago.cognition.language.trace_dual_ce import mixed_role_geometry_loss
from ziwago.cognition.language.eos_objective import eos_rank_margin, eos_metrics, validate_eos_labels
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle
from ziwago.organism.trainer_handoff import data_sha256


@dataclass(frozen=True)
class FrozenReplayBatch:
    """One scored position per row, no padding except physical tick evidence.

    case_ids are unique position IDs; family_ids identify all related examples
    (including paraphrases and role-swaps). tick_ids are physical dwells,
    increasing, padded with -1; winning and grounded are per-tick booleans,
    where grounded attests same-tick cortical support for all final winners.
    Each row's event validity must follow the OR of the winner observations.
    role.mesh_bins are exactly the four native pooled vector bins (not raw
    ticks). captured_post_role is a separately captured SLL feature before
    decoder-axis projection, not a feature supplied as a substitute for bins.
    Targets/foils are actual token IDs, never column indices.
    """
    case_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    pre_role: torch.Tensor
    role: RoleTraceBatch
    captured_post_role: torch.Tensor
    tick_ids: torch.Tensor
    winning: torch.Tensor
    grounded: torch.Tensor
    targets: torch.Tensor
    foils: torch.Tensor | None = None
    foil_mask: torch.Tensor | None = None
    eos_class: torch.Tensor | None = None  # independent prefix annotation; pinned in capture SHA


@dataclass(frozen=True)
class FrozenReplayConfig:
    max_train_positions: int = 2048  # total including repeated epochs
    max_dev_positions: int = 1024
    max_capture_tick_cells: int = 262144  # evidence matrix, including padding
    max_seconds: float = 120.
    epochs: int = 1
    batch_size: int = 64
    lr: float = .03
    scale: float = 8.
    raw_weight: float = .25
    margin: float = .1
    margin_weight: float = .25
    chunk: int = 4096
    rank_cache_bytes: int = 64*1024*1024
    eos_diagnostics: bool = False
    eos_continue_weight: float = 0.
    eos_stop_weight: float = 0.
    eos_margin: float = .1

    def validate(self):
        if type(self.rank_cache_bytes) is not int or self.rank_cache_bytes<0:raise ValueError("Invalid metric rank cache byte budget")
        for name in ('max_train_positions', 'max_dev_positions', 'max_capture_tick_cells', 'epochs', 'batch_size', 'chunk'):
            if type(getattr(self,name)) is not int or getattr(self,name) < 1:
                raise ValueError(f'Invalid {name}')
        for name in ('max_seconds', 'lr', 'scale', 'raw_weight', 'margin', 'margin_weight', 'eos_continue_weight', 'eos_stop_weight', 'eos_margin'):
            v = getattr(self,name)
            if type(v) not in (int,float) or not math.isfinite(v) or v < 0:
                raise ValueError(f'Invalid {name}')
        if type(self.eos_diagnostics) is not bool:
            raise ValueError('Invalid EOS diagnostics flag')
        if not self.lr or not self.scale or not self.max_seconds or self.raw_weight > 1:
            raise ValueError('Invalid objective/time budget')


def _payload(batch):
    if not isinstance(batch, FrozenReplayBatch) or not isinstance(batch.role, RoleTraceBatch):
        raise ValueError('Typed frozen replay and role batches required')
    # Preserve shared tensor aliases so data_sha256 can memoize logically.
    return {f.name: ({r.name:getattr(batch.role,r.name) for r in fields(batch.role)}
                     if f.name=='role' else getattr(batch,f.name)) for f in fields(batch)
            if f.name != 'eos_class' or batch.eos_class is not None}


def replay_capture_sha256(anchor, train, dev):
    """Pin exact caller capture before fitting. Does not certify its origin."""
    return data_sha256({'format':'ziwago.trace-frozen-replay.v1','anchor':anchor,
                        'train':_payload(train),'dev':_payload(dev)})


def _native_columns_reference(t, mask, shape, mapping, source_device, device):
    """Original per-position supervision conversion, retained as fallback."""
    if not torch.is_tensor(t) or t.dtype!=torch.long or t.device!=source_device or t.shape!=shape:
        raise ValueError('Invalid native token supervision')
    result=torch.zeros_like(t,device='cpu')
    for idx in mask.nonzero().cpu().tolist():
        key=tuple(idx)
        token=int(t[key])
        if token not in mapping:
            raise ValueError('Supervision token not registered in native projector')
        result[key]=mapping[token]
    return result.to(device)


def _native_columns(t, mask, shape, mapping, source_device, device):
    """Exact ordered native lookup without per-position transfers.

    Boolean indexing enumerates the same logical row-major order as nonzero.
    Only selected IDs are copied; masked foils remain zero and are not looked
    up. Unusual mapping values/devices/shapes take the original conversion.
    No table is cached (native registration can change between captures).
    """
    if not torch.is_tensor(t) or t.dtype!=torch.long or t.device!=source_device or t.shape!=shape:
        raise ValueError('Invalid native token supervision')
    if (type(mapping) is not dict or type(t) is not torch.Tensor or type(mask) is not torch.Tensor or mask.dtype!=torch.bool
            or mask.shape!=t.shape or mask.device!=t.device
            or t.layout!=torch.strided or mask.layout!=torch.strided
            or t.device.type not in ('cpu','cuda')):
        return _native_columns_reference(t,mask,shape,mapping,source_device,device)
    selected=t[mask].detach().cpu().tolist()
    columns=[]
    for token in selected:
        if token not in mapping:
            raise ValueError('Supervision token not registered in native projector')
        col=mapping[token]
        if type(col) is not int or not -(1<<63)<=col<(1<<63):
            return _native_columns_reference(t,mask,shape,mapping,source_device,device)
        columns.append(col)
    result=torch.zeros_like(t,device='cpu')
    if columns:
        result[mask.detach().cpu()]=torch.tensor(columns,dtype=torch.long,device='cpu')
    return result.to(device)


def _prepare(batch, loop, device):
    _payload(batch)
    x = batch.pre_role
    if not torch.is_tensor(x) or x.ndim != 2 or x.shape[1] != 516 or not len(x):
        raise ValueError('Expected nonempty [N,516] pre-role matrix')
    n=len(x); dev=x.device
    for name in ('case_ids','family_ids'):
        ids=getattr(batch,name)
        if not isinstance(ids,tuple) or len(ids)!=n or any(not isinstance(i,str) or not i.strip() for i in ids):
            raise ValueError(f'Explicit {name} per position required')
    if len(set(batch.case_ids))!=n:
        raise ValueError('Duplicate replay position IDs')
    batch.role.validate(x)
    if batch.role.mesh_bins.shape!=(n,4,256) or batch.role.tick_valid is not None:
        raise ValueError('Require all four physical pooled Mesh bins, no ragged bin masks')
    ticks=batch.tick_ids
    if (not torch.is_tensor(ticks) or ticks.ndim!=2 or ticks.shape[0]!=n or not ticks.shape[1]
            or ticks.dtype!=torch.long or ticks.device!=dev or bool((ticks < -1).any())):
        raise ValueError('Physical tick evidence required')
    physical=ticks>=0
    if (not bool(physical[:,0].all()) or bool((physical[:,1:] & ~physical[:,:-1]).any())
            or bool(((ticks[:,1:]<=ticks[:,:-1]) & physical[:,1:]).any())):
        raise ValueError('Invalid physical tick ordering or padding')
    for mask in (batch.winning,batch.grounded):
        if not torch.is_tensor(mask) or mask.dtype!=torch.bool or mask.device!=dev or mask.shape!=ticks.shape or bool((mask & ~physical).any()):
            raise ValueError('Explicit per-tick event/grounding evidence required')
    if bool((batch.winning & ~batch.grounded).any()) or not torch.equal(batch.winning.any(1),batch.role.eventful):
        raise ValueError('Physical event validity inconsistent with final Mesh winners')
    silent=~batch.role.eventful
    if bool(x[silent].count_nonzero()) or bool(batch.role.mesh_bins[silent].count_nonzero()):
        raise ValueError('Silent dwell must have zero physiological features and bins')
    # Reject purported live signal with no supporting physical evidence. Some
    # cancellation cases might legitimately have zero pooled bins; this
    # conservative F0 solver excludes rather than hallucinates such rows.
    if bool((x[~silent].count_nonzero(1)==0).any()) or bool((batch.role.mesh_bins[~silent].count_nonzero((1,2))==0).any()):
        raise ValueError('Eventful dwell missing nonzero captured physical features')
    observed=batch.captured_post_role
    reconstructed=apply_native_role_gate(x,batch.role)
    if (not torch.is_tensor(observed) or observed.shape!=x.shape or observed.dtype!=x.dtype or observed.device!=dev
            or not torch.isfinite(observed).all() or bool(observed[silent].count_nonzero())
            or not torch.allclose(observed,reconstructed,rtol=2e-6,atol=2e-7)):
        raise ValueError('Captured post-role feature parity failure')
    # Native decoder axis exactly once; no state reset, override or rebase.
    read=loop.decoder_input(reconstructed.detach().to(device)).detach()
    def columns(t,mask,shape):
        return _native_columns(t,mask,shape,loop.token_to_col,dev,device)
    yes=torch.ones(n,device=dev,dtype=torch.bool)
    y=columns(batch.targets,yes,(n,))
    foil=fm=None
    if batch.foils is not None:
        f=batch.foils;fm=batch.foil_mask
        if not torch.is_tensor(f) or f.ndim!=2 or f.shape[0]!=n or not f.shape[1] or not torch.is_tensor(fm) or fm.shape!=f.shape or fm.dtype!=torch.bool or fm.device!=dev:
            raise ValueError('Foils require explicit mask')
        foil=columns(f,fm,f.shape);fm=fm.to(device)
        if bool(((foil==y[:,None]) & fm).any()):
            raise ValueError('True target cannot be its own foil')
    elif batch.foil_mask is not None:
        raise ValueError('Unexpected foil mask')
    return read,y,batch.role.eventful.to(device),foil,fm


def fit_frozen_replay(core, train, dev, *, anchor_path, anchor_receipt,
                      expected_capture_sha256, config=FrozenReplayConfig(), device='cpu'):
    """Bounded external F0 solver. Returns export, NOT_ACCEPTED bundle, report.

    All existing output columns participate in CE; no universal-vocabulary
    claims for partial recipients. Data must fit declared budgets; the wall
    cap is cooperative (one finite batch may overrun), and a timeout fails
    closed rather than returning an unmeasured partial candidate.
    """
    config.validate();device=torch.device(device);started=time.monotonic()
    def check_time():
        if time.monotonic()-started>=config.max_seconds:
            raise TimeoutError('Frozen replay time budget exhausted; no candidate')
    if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Unavailable fitting device')
    _payload(train);_payload(dev)
    if (len(train.case_ids)*config.epochs>config.max_train_positions
            or len(dev.case_ids)>config.max_dev_positions):
        raise ValueError('Replay position budget exceeded')
    if (not torch.is_tensor(train.tick_ids) or not torch.is_tensor(dev.tick_ids)
            or train.tick_ids.numel()+dev.tick_ids.numel()>config.max_capture_tick_cells):
        raise ValueError('Replay physical evidence budget exceeded')
    if set(train.case_ids)&set(dev.case_ids) or set(train.family_ids)&set(dev.family_ids):
        raise ValueError('Train/dev family or position leakage')
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    original=export_native_bundle(core);anchor=original['original']
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED' or proof.get('anchor')!=anchor:
        raise RuntimeError('Exact anchor preflight failed')
    if anchor['binding_slice']!=[128,384]:
        raise ValueError('Frozen replay requires native 516D coincidence geometry')
    loop=core.spiking_language_loop
    base=original['weights']['decoder_sll']['w_projector']
    ids=list(loop.token_ids)
    if len(ids)<2 or len(set(ids))!=len(ids) or base.shape!=(516,len(ids)) or loop.token_to_col!={v:i for i,v in enumerate(ids)}:
        raise ValueError('Invalid fixed native vocabulary order')
    if expected_capture_sha256 != replay_capture_sha256(anchor,train,dev):
        raise ValueError('Capture digest mismatch')
    r,y,event,f,mask=_prepare(train,loop,device)
    dr,dy,de,_,_=_prepare(dev,loop,device)
    if not bool(event.any()) or not bool(de.any()):
        raise ValueError('Both train and dev require eventful positions')
    eos_on = bool(config.eos_diagnostics or config.eos_continue_weight or config.eos_stop_weight)
    eos_id = getattr(core, 'eos_token_id', None)
    if eos_on or train.eos_class is not None or dev.eos_class is not None:
        if type(eos_id) is not int or eos_id not in loop.token_to_col:
            raise ValueError('Native EOS ID not registered')
        for batch in (train,dev):
            if eos_on or batch.eos_class is not None:
                validate_eos_labels(batch.targets,batch.eos_class,eos_id)
    if eos_on:
        ec=loop.token_to_col[eos_id]
        train_cl,dev_cl=train.eos_class.to(device),dev.eos_class.to(device)
        if ((config.eos_continue_weight and not bool(((train_cl==1)&event).any()))
                or (config.eos_stop_weight and not bool(((train_cl==2)&event).any()))):
            raise ValueError('Requested EOS objective class lacks eventful training evidence')
    w=base.detach().clone().to(device).requires_grad_(True)
    check_time()
    before=raw_scaled_metrics(dr,w,dy,eventful=de,scale=config.scale,chunk=config.chunk,rank_cache_bytes=config.rank_cache_bytes)
    before_eos=eos_metrics(dr,w,dy,dev_cl,de,eos_column=ec,chunk=config.chunk,rank_cache_bytes=config.rank_cache_bytes) if eos_on else None
    updates=skipped=attempted=eventful=0
    for _ in range(config.epochs):
        for start in range(0,len(r),config.batch_size):
            check_time(); sl=slice(start,start+config.batch_size)
            rr,yy,ee=r[sl],y[sl],event[sl];attempted+=len(rr)
            ne=int(ee.sum());eventful+=ne
            if not ne:
                skipped+=1;continue
            ff=f[sl] if f is not None else torch.zeros_like(yy)[...,None]
            fm=mask[sl] if mask is not None else (torch.ones_like(ff,dtype=torch.bool) if f is not None else torch.zeros_like(ff,dtype=torch.bool))
            loss=mixed_role_geometry_loss(rr,w,yy,valid=torch.ones_like(ee),eventful=ee,scale=config.scale,
                raw_weight=config.raw_weight,foils=ff,foil_mask=fm,margin=config.margin,
                margin_weight=config.margin_weight if f is not None else 0.,chunk=config.chunk)
            if config.eos_continue_weight or config.eos_stop_weight:
                loss=loss+eos_rank_margin(rr,w,yy,train_cl[sl],ee,eos_column=ec,
                    continue_weight=config.eos_continue_weight,stop_weight=config.eos_stop_weight,
                    margin=config.eos_margin,chunk=config.chunk)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Invalid replay objective')
            grad,=torch.autograd.grad(loss,w)
            next_w=projector_tangent_step(w,grad,learning_rate=config.lr)
            if torch.equal(next_w,w):
                skipped+=1;continue
            w=next_w.detach().requires_grad_(True);updates+=1
    if not updates:
        raise RuntimeError('No learning-bearing frozen replay update')
    check_time()
    after=raw_scaled_metrics(dr,w,dy,eventful=de,scale=config.scale,chunk=config.chunk,rank_cache_bytes=config.rank_cache_bytes)
    proposed={slot:{name:t.clone() for name,t in weights.items()} for slot,weights in original['weights'].items()}
    proposed['decoder_sll']['w_projector']=w.detach().cpu()
    changed=[slot for slot in proposed if data_sha256(proposed[slot])!=data_sha256(original['weights'][slot])]
    if changed!=['decoder_sll']:
        raise RuntimeError('F0 must change only the decoder')
    candidate=make_native_bundle(original,proposed,learning_rule_id=('trace_frozen_replay_raw_scaled_eos_rank_v2' if config.eos_continue_weight or config.eos_stop_weight else 'trace_frozen_replay_raw_scaled_tangent_sgd_v1'),live_refinement_mode='chemistry_gain_only')
    if export_native_bundle(core)['export_sha256']!=original['export_sha256']:
        raise RuntimeError('Paused source changed')
    if expected_capture_sha256!=replay_capture_sha256(anchor,train,dev):
        raise RuntimeError('Replay capture mutated during fit')
    check_time()
    report={'status':'NOT_ACCEPTED','scope':'decoder_only','feature_provenance':'caller-supplied captured native trace; provenance and causality NOT independently verified',
            'changed_slots':changed,'anchor_verified':True,'capture_sha256':expected_capture_sha256,
            'before':before,'after':after,'attempted_positions':attempted,'eventful_positions':eventful,
            'updates':updates,'skipped_batches':skipped,'vocabulary_columns':len(ids),'complete_tokenizer_vocabulary':set(ids)==set(core._id_to_token_raw),
            'scale':config.scale,'raw_weight':config.raw_weight,'rank_cache_bytes':config.rank_cache_bytes,'fit_seconds_including_preflight':time.monotonic()-started,
            'actual_native_ticks':0,'reported_capture_tick_cells':train.tick_ids.numel()+dev.tick_ids.numel(),
            'reported_capture_ticks':int((train.tick_ids>=0).sum()+(dev.tick_ids>=0).sum()),'capture_ticks_cost_included':False,'x':None,'retention_tested':False,
            'assimilation_claimed':False,'release_permitted':False,'reserve_evaluated':False}
    if eos_on:
        report['eos']={'native_token_id':eos_id,'column':ec,'before':before_eos,
            'after':eos_metrics(dr,w,dy,dev_cl,de,eos_column=ec,chunk=config.chunk,rank_cache_bytes=config.rank_cache_bytes),
            'continue_weight':config.eos_continue_weight,'stop_weight':config.eos_stop_weight,
            'margin':config.eos_margin,'inference_modified':False}
        check_time()
    return original,candidate,report

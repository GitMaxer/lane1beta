"""TRACE-FIRST opt-in external Flat trainer (F1). Never accepts/deploys a slot.

Annotated role inputs are an explicit oracle *input* experiment, not evidence
of raw-text role extraction. Grouped token dynamics and predicted Mesh bins
are approximate. Exact physical trace replay uses trace_role_geometry alone.
The real paused receiver is used only for preflight/export, not bulk fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from functools import lru_cache
import math, random, time
from typing import Mapping
import torch

from ziwago.cortex.grouped_external_cortex import GroupedExternalCortex, _pool_matrix
from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout
from ziwago.cortex.full_flat_trainer import causal_afferents, _trim_mask, balanced_zone_mse
from ziwago.cognition.language.trace_corpus import (CompiledCorpus, TraceWindows, FORMAT, EOS_ID,
    _record_stream_digest, CurriculumCandidate, select_curriculum)
from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics, projector_tangent_step
from ziwago.cognition.language.trace_dual_ce import mixed_role_geometry_loss
from ziwago.cognition.language.eos_objective import (classify_eos_prefix, eos_rank_margin, eos_metrics, CONTINUE, STOP)
from ziwago.cognition.language.role_vsa import role_trace, operator_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.trace_anchor import preflight_trace_anchor

VOCAB = 50257

@dataclass(frozen=True)
class TraceFitConfig:
    # Deliberately small explicit research budget; scale is a separate decision.
    max_positions: int = 2048
    max_seconds: float = 120.
    max_dev_positions: int = 1024
    epochs: int = 1
    batch_size: int = 8
    sequence_length: int = 32
    context_tokens: int = 128
    groups: int = 64
    decoder_lr: float = .03
    dynamics_lr: float = .0002
    scale_start: float = 8.
    scale_end: float = 1.
    raw_weight: float = .25
    margin: float = .1
    margin_weight: float = .25
    alignment_weight: float = .25
    alignment_interval: int = 16
    chunk: int = 4096
    rank_cache_bytes: int = 64*1024*1024
    seed: int = 20261225
    annotated_input: bool = False
    scope: str = 'full'  # or decoder_only
    eos_diagnostics: bool = False
    eos_continue_weight: float = 0.
    eos_stop_weight: float = 0.
    eos_margin: float = .1
    strict_exposure: bool = False
    trim_trailing_pad: bool = False
    def validate(self):
        if type(self.rank_cache_bytes) is not int or self.rank_cache_bytes<0:raise ValueError("Invalid metric rank cache byte budget")
        for k in ('max_positions','max_dev_positions','epochs','batch_size','sequence_length','groups','chunk','alignment_interval'):
            if type(getattr(self,k)) is not int or getattr(self,k)<1:raise ValueError(f'Invalid {k}')
        if type(self.context_tokens) is not int or self.context_tokens<0 or type(self.seed) is not int:
            raise ValueError('Invalid context or seed')
        for k in ('max_seconds','decoder_lr','dynamics_lr','scale_start','scale_end'):
            v=getattr(self,k)
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0:raise ValueError(f'Invalid {k}')
        for k in ('raw_weight','margin','margin_weight','alignment_weight','eos_continue_weight','eos_stop_weight','eos_margin'):
            v=getattr(self,k)
            if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError(f'Invalid {k}')
        if self.raw_weight>1 or type(self.annotated_input) is not bool or self.scope not in ('full','decoder_only','dynamics_only'):
            raise ValueError('Invalid objective or scope')
        if any(type(getattr(self,k)) is not bool for k in ('eos_diagnostics','strict_exposure','trim_trailing_pad')):
            raise ValueError('Invalid research mode flag')
        if self.strict_exposure and (self.scope=='decoder_only' or not self.alignment_weight):raise ValueError('Strict exposure requires active dynamics alignment')

    @property
    def eos_enabled(self):
        return self.eos_diagnostics or bool(self.eos_continue_weight or self.eos_stop_weight)


def _encode_annotation(annotation, token_sdr):
    """Only input-side annotation accepted; no response or foil argument."""
    roles, query_role=annotation
    role_codes={}
    for key,ids in roles.items():
        if not ids:raise ValueError('Empty role token span')
        codes=[token_sdr(int(t)).detach().float().reshape(8,256).cpu() for t in ids]
        code=torch.stack(codes).amax(dim=0)
        role_codes[key]=code
    out=role_trace(role_codes,query_role).reshape(8,256)
    if int(out.count_nonzero())!=40 or not torch.isfinite(out).all():
        raise ValueError('Invalid native annotation trace')
    return out


def _foil_divergence(record):
    """One *token* margin at first differing token, not sequence-level evidence.

    Shared-prefix foils are valid only where the canonical gold prefix is equal
    and the foil next token is not that of any acceptable response at this
    prefix. EOS participates explicitly; no candidate mask ever enters CE.
    """
    if record.teacher.foil_ids is None:return None
    gold=record.teacher.answer_ids+(EOS_ID,)
    foil=record.teacher.foil_ids+(EOS_ID,)
    for i,(a,b) in enumerate(zip(gold,foil)):
        if a==b:continue
        for other in record.teacher.acceptable_ids:
            seq=other+(EOS_ID,)
            if i<len(seq) and seq[:i]==gold[:i] and seq[i]==b:return None
        return len(record.raw.prompt_ids)-1+i,b
    return None


class TraceBatchStream:
    """Finite family-disjoint windows; deterministic order; labels never features.

    The first answer onset can get a role trace built only from verified prompt
    spans. If the full scene is outside the unscored prefix, the annotation is
    withheld and counted; multiple-predicate events are not guessed.
    """
    def __init__(self, corpus: CompiledCorpus, split, config: TraceFitConfig, token_sdr=None, keys=None):
        if split not in ('train','dev'):raise ValueError('Blind reserve is excluded from fitting and selection')
        self.split=split;self.config=config
        records=corpus.shard(split)
        if keys is not None:
            if split!='train':raise ValueError('Curriculum may only select train data')
            terms=set(keys)
            if len(terms)!=len(keys) or terms-{r.key for r in records}:raise ValueError('Unknown or repeated train curriculum key')
            records=tuple(r for r in records if r.key in terms)
        if not records:raise ValueError(f'Empty {split} corpus')
        self.windows=TraceWindows(records,config.sequence_length,context=config.context_tokens)
        self.annotation={};self.foils={};self.annotated_skipped=0
        for r in records:
            self.foils[r.key]=_foil_divergence(r)
            if config.annotated_input:
                # Explicit oracle input arm. Do not silently disambiguate a
                # multi-predicate scene. Its text still participates in CE.
                a=r.trace_annotation() if len(r.teacher.predicates)==1 else None
                if a is None or len(r.raw.prompt_ids)-1>config.context_tokens:
                    self.annotated_skipped+=1
                else:
                    if token_sdr is None:raise ValueError('Annotated arm needs original native VSA encoder')
                    self.annotation[r.key]=a
        self._get_trace=lru_cache(maxsize=4096)(lambda key:_encode_annotation(self.annotation[key],token_sdr))
    def iter(self,epoch=0):
        n=len(self.windows)
        rng=random.Random(self.config.seed+epoch);offset=rng.randrange(n);stride=1 if n==1 else rng.randrange(1,n)
        while math.gcd(stride,n)!=1:stride+=1
        for start in range(0,n,self.config.batch_size):
            rows=[];roles=[];present=[];foils=[];fm=[];classes=[]
            for j in range(start,min(n,start+self.config.batch_size)):
                i=(offset+j*stride)%n
                x,y,v,m=self.windows[i]; record,pos=self.windows.index[i]
                left=max(0,pos-self.config.context_tokens)
                f=torch.zeros_like(y).unsqueeze(-1);mask=torch.zeros_like(f,dtype=torch.bool)
                foil=self.foils[record.key]
                if foil is not None:
                    absolute,col=foil
                    local=absolute-left
                    if 0<=local<len(y) and m[local]:f[local,0]=col;mask[local,0]=True
                foils.append(f);fm.append(mask);rows.append((x,y,v,m))
                if self.config.eos_enabled:
                    cls=torch.zeros_like(y)
                    for local in m.nonzero().flatten().tolist():
                        i=left+local-(len(record.raw.prompt_ids)-1)
                        cls[local]=classify_eos_prefix(record.teacher.answer_ids,record.teacher.acceptable_ids,i)
                    classes.append(cls)
                if self.config.annotated_input:
                    t=torch.zeros(len(x),8,256);p=torch.zeros_like(v)
                    # Causal onset only; replay it unscored if a later context
                    # window contains the entire prompt and the original onset.
                    local=len(record.raw.prompt_ids)-1-left
                    if (record.key in self.annotation and left==0 and 0<=local<len(x) and v[local]):
                        t[local]=self._get_trace(record.key);p[local]=True
                    roles.append(t);present.append(p)
            x,y,v,m=(torch.stack(t) for t in zip(*rows))
            batch=(x,y,v,m,(torch.stack(roles) if roles else None),(torch.stack(present) if present else None),torch.stack(foils),torch.stack(fm))
            if self.config.eos_enabled:batch=(*batch,torch.stack(classes))
            if self.config.trim_trailing_pad:
                end=int(v.any(0).nonzero()[-1])+1
                batch=tuple(t[:,:end].contiguous() if t is not None else None for t in batch)
            yield batch


def _table(core,device):
    with torch.no_grad():
        e=core.vsa_encoder;compile_fn=getattr(e,'compile_cortical_table',None)
        table=compile_fn(range(VOCAB)) if callable(compile_fn) else torch.stack([e.project_token_to_cortex(i) for i in range(VOCAB)])
        ids=sorted({0,VOCAB-1,*range(0,VOCAB,max(1,VOCAB//32))})
        reference=torch.stack([e.project_token_to_cortex(i) for i in ids])
        if not torch.equal(table[ids],reference):raise ValueError('VSA table parity failure')
        if table.shape!=(VOCAB,64) or not torch.isfinite(table).all():raise ValueError('Invalid VSA table')
        return table.detach().float().to(device)


def _read(model,head,table,batch,device):
    x,y,v,m,trace,present,foil,fm=(t.to(device) if t is not None else None for t in batch[:8])
    # Exactly the causal F1 input. Neither y nor foils touch this call.
    u=causal_afferents(table,x,v)
    acts,gates=model(u)
    read,events,_=head.features(acts,gates,u,role_trace=trace,role_present=present)
    return read,events,y,m,foil,fm,present


@torch.no_grad()
def _evaluate(model,head,table,stream,device,inverse,cfg,eos_column=None):
    totals={'positions':0,'eventful_positions':0,'correct':0,'role_scored_positions':0,'role_eventful_positions':0}
    sums={};denoms={};eos_rows=[]
    for batch in stream.iter(0):
        if totals['positions']>=cfg.max_dev_positions:break
        read,events,y,m,_,_,present=_read(model,head,table,batch,device)
        m=_trim_mask(m,cfg.max_dev_positions-totals['positions'])
        r=raw_scaled_metrics(read,head.projector,inverse[y],valid=m,eventful=events,scale=cfg.scale_start,chunk=cfg.chunk,rank_cache_bytes=cfg.rank_cache_bytes)
        for k in ('positions','eventful_positions','correct'):totals[k]+=r[k]
        if cfg.eos_enabled:
            eos_rows.append(eos_metrics(read[m],head.projector,inverse[y[m]],batch[8].to(device)[m],events[m],
                                        eos_column=eos_column,chunk=cfg.chunk,rank_cache_bytes=cfg.rank_cache_bytes))
        if present is not None:
            totals['role_scored_positions']+=int((present&m).sum());totals['role_eventful_positions']+=int((present&m&events).sum())
        for k,v in r.items():
            if k in totals or v is None:continue
            n=r['eventful_positions'] if 'eventful' in k else r['positions']
            sums[k]=sums.get(k,0.)+n*v;denoms[k]=denoms.get(k,0)+n
    if not totals['positions']:raise ValueError('No dev positions')
    result={**totals,**{k:sums[k]/denoms[k] for k in sums if denoms[k]},'scaled_metric_scale':cfg.scale_start,'dev_position_cap':cfg.max_dev_positions}
    if cfg.eos_enabled:
        e={k:sum(r[k] for r in eos_rows) for k in ('eventful','eventless','unknown','unknown_total')}
        for label in ('continue','stop'):
            rows=[r[label] for r in eos_rows];counts={k:sum(r[k] for r in rows) for k in ('total','n','eos_top1','target_correct')}
            e[label]={**counts,**{k:sum(r[k]*r['n'] for r in rows if r['n'])/counts['n'] if counts['n'] else None
                      for k in ('mean_eos_p','mean_eos_rank','mean_eos_margin','mean_target_nll')}}
        result['eos']=e
    return result


def _protected_lift(core,original,model,proposed,protection):
    """Optional constrained projection of *actual materialized* coarse deltas.

    All protected inputs must be explicitly pinned to the same anchor. Missing
    directions never become fake zero constraints. No fallback on solver error.
    This is only frozen linear response protection, not retention proof.
    """
    from ziwago.cortex.compatibility_lift import lift_native_weights
    if (not isinstance(protection,Mapping) or protection.get('runtime_sha256')!=original['original']['runtime_sha256']
            or not isinstance(protection.get('paths'),Mapping) or not protection['paths']):
        raise ValueError('Protection must name exact anchor and explicit path directions')
    receipts={}
    for slot,paths in protection['paths'].items():
        if slot not in original['weights'] or not slot.startswith('cortex/') or not isinstance(paths,Mapping) or not paths:
            raise ValueError('Invalid protected native slot')
        z=int(slot.split('/')[-1]);col=core.moe_cortex.columns[z]
        for name,value in paths.items():
            if name not in model.paths or not isinstance(value,Mapping) or 'inputs' not in value:
                raise ValueError('Invalid protected cortical path')
            path=model.paths[name];base=original['weights'][slot][name].detach().cpu()
            syn=getattr(col,name)
            release=(syn.u_syn*float(syn.stp_gain)*syn.mask).detach().float().cpu()
            mutable=path.mask[z].detach().cpu();cap=path.cap[z].detach().float().cpu()
            if base.dtype!=torch.float32:
                raise ValueError('Protected grouped lift currently supports FP32 native cortical owners')
            x_old=torch.as_tensor(value['inputs']).detach().cpu().double()
            if (x_old.ndim!=2 or x_old.shape[0]!=base.shape[1] or x_old.shape[1]<1
                    or not torch.isfinite(x_old).all() or bool((x_old.norm(dim=0)==0).any())):
                raise ValueError('Protection directions must be nonempty finite nonzero native input columns')
            # Reject vacuous protected constraints, not just empty arrays.
            influence=(mutable & (cap>0) & (release!=0)).double()@x_old.square()
            if bool((influence.sum(dim=0)==0).any()):raise ValueError('Protected direction has no mutable effective support')
            delta=(proposed[slot][name].double()-base.double())*release.double()
            target=_pool_matrix(delta.unsqueeze(0),path.g,path.p)[0]
            # If P is identity, protection implies the exact coarse response
            # also vanishes. Detect obvious incompatible trained goals early.
            if path.p==base.shape[1]:
                allowed=1e-6+(1e-6+1e-5*target.abs())@x_old.abs()
                if bool(((target@x_old).abs()>allowed).any()):
                    raise ValueError('Trained coarse target conflicts with old protected inputs; revise proposal')
            # Cast to native dtype, independently revalidate after materialization.
            result=lift_native_weights(base.numpy(),target.numpy(),mutable.numpy(),-cap.numpy(),cap.numpy(),
                protected_inputs=x_old.numpy(),
                metric=torch.as_tensor(value.get('metric',1.)).detach().cpu().numpy(),release=release.numpy(),
                atol=1e-6,rtol=1e-5,step_tol=1e-8,max_iterations=512)
            proposed[slot][name]=torch.from_numpy(result.weights.copy()).to(base.dtype)
            receipts[f'{slot}/{name}']={**result.diagnostics,'protected_input_sha256':data_sha256(x_old),'protected_columns':x_old.shape[1],
                'metric_sha256':data_sha256(torch.as_tensor(value.get('metric',1.)).detach().cpu()),
                'protection_coordinate':'effective_at_anchor','provenance':'caller-supplied anchor-bound directions'}
    return receipts



def _calibration(cal, original, corpus, device, cfg):
    z,n=original['original']['topology'];counts=[0]*z;traces=[]
    if cal is None:
        if cfg.strict_exposure:raise ValueError('Explicit train-only exposed calibration required')
        return [],counts,None
    if cfg.scope=='decoder_only':raise ValueError('State calibration requires a dynamics fit')
    if (not isinstance(cal,Mapping) or cal.get('runtime_sha256')!=original['original']['runtime_sha256']
            or cal.get('corpus_records_sha256')!=corpus.manifest['records_sha256']
            or not isinstance(cal.get('traces'),(list,tuple)) or not cal['traces']):
        raise ValueError('Calibration must identify the exact source and compiled corpus')
    if 'calibration_sha256' in cal and cal['calibration_sha256']!=data_sha256({k:v for k,v in cal.items() if k!='calibration_sha256'}):
        raise ValueError('Calibration evidence digest mismatch')
    train_keys={r.key for r in corpus.shard('train')}
    exposure_counts=[0]*z
    for row in cal['traces']:
        if not isinstance(row,Mapping) or row.get('record_key') not in train_keys:
            raise ValueError('Calibration evidence must identify train-only records')
        aff,observed,rates=(row.get(k) for k in ('afferents','native_read','native_rates'))
        if (not all(torch.is_tensor(t) and t.is_floating_point() and torch.isfinite(t).all() for t in (aff,observed,rates))
                or aff.ndim!=2 or aff.shape[1]!=64 or not len(aff) or observed.shape!=(len(aff),516)
                or rates.shape!=(len(aff),z,n) or bool(((rates<0)|(rates>1)).any())):
            raise ValueError('Invalid native reference trace geometry')
        trace,present=row.get('role_trace'),row.get('role_present')
        if trace is not None:
            if (not cfg.annotated_input or not torch.is_tensor(trace) or trace.shape!=(len(aff),8,256)
                    or not trace.is_floating_point() or not torch.isfinite(trace).all() or bool((trace<0).any())
                    or not torch.is_tensor(present) or present.dtype!=torch.bool or present.shape!=(len(aff),)):
                raise ValueError('Calibration role mode/trace mismatch')
            trace,present=trace[None].detach().to(device=device,dtype=torch.float32),present[None].detach().to(device)
        elif present is not None:raise ValueError('Calibration role presence needs explicit trace')
        active=rates.abs().sum(-1)>0
        exposure=row.get('exposed')
        if cfg.strict_exposure:
            if (not torch.is_tensor(exposure) or exposure.dtype!=torch.bool or exposure.shape!=active.shape
                    or exposure.device!=active.device or bool((active&~exposure).any()) or not bool(exposure.any())):
                raise ValueError('Explicit per-position zone exposure required; dormant is not observed silence')
            exposure_counts=[a+int(b) for a,b in zip(exposure_counts,exposure.sum(0).tolist())]
            exposure=exposure.detach().to(device)
        elif exposure is not None:raise ValueError('Explicit exposure requires strict_exposure')
        counts=[a+int(b) for a,b in zip(counts,active.sum(0).tolist())]
        traces.append((aff.detach().to(device=device,dtype=torch.float32),observed.detach().to(device=device,dtype=torch.float32),
            rates.detach().to(device=device,dtype=torch.float32),trace,present,exposure))
    if cfg.strict_exposure and not all(exposure_counts):
        raise ValueError('Strict calibration lacks explicit exposure of every zone')
    return traces,counts,exposure_counts if cfg.strict_exposure else None


def fit_trace_first(core, corpus: CompiledCorpus, *, anchor_path, anchor_receipt, config=TraceFitConfig(),
                    device='cpu', protection=None, curriculum=None, calibration=None, emit=None):
    """Fit only detached native-coordinate parameters; return NOT_ACCEPTED.

    Caller must supply the actual paused initialized organism and an atomically
    saved verified full-runtime anchor. Corpus is explicit structured input;
    reserve is never evaluated. No automatic registration, stage, clock,
    chemistry updates, inference or acceptance are performed here.
    """
    total_start=time.monotonic();config.validate();device=torch.device(device);emit=emit or (lambda _:None)
    if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):raise ValueError('Unavailable device')
    if not isinstance(corpus,CompiledCorpus) or corpus.manifest.get('format')!=FORMAT or corpus.manifest.get('tokenizer_sha256')!=core.tokenizer_sha256:
        raise ValueError('Compiled corpus must match actual recipient tokenizer')
    corpus.verify_disjoint()
    if corpus.manifest.get('records_sha256')!=_record_stream_digest(asdict(r) for r in corpus.records):
        raise ValueError('Corpus record digest mismatch')
    choice=None;selection_receipt=None
    if curriculum is not None:
        if not isinstance(curriculum,Mapping) or set(curriculum)!={'candidates','options'}:
            raise ValueError('Explicit train-only curriculum candidate list and options required')
        records={r.key:r for r in corpus.shard('train')}
        candidates=tuple(curriculum['candidates'])
        if not all(isinstance(c,CurriculumCandidate) and c.key in records and c.component_id==records[c.key].component_id for c in candidates):
            raise ValueError('Curriculum candidate not in the exact train family')
        selected,selection_receipt=select_curriculum(candidates,**curriculum['options'])
        choice=tuple(c.key for c in selected)
        selection_receipt={**selection_receipt,'selected_keys_sha256':data_sha256(list(choice)),'selected_records':len(choice)}
    ids=list(core.spiking_language_loop.token_ids)
    if len(ids)!=VOCAB or set(ids)!=set(range(VOCAB)) or core.spiking_language_loop.token_to_col!={v:i for i,v in enumerate(ids)}:
        raise ValueError('Register complete native vocabulary BEFORE anchor export')
    eos_column=None
    if config.eos_enabled:
        if core.eos_token_id!=EOS_ID or core.eos_token_id not in core.spiking_language_loop.token_to_col:
            raise ValueError('Native EOS differs from compiled corpus')
        eos_column=core.spiking_language_loop.token_to_col[core.eos_token_id]
    # Verify a real checkpoint round-trip BEFORE expensive external allocation.
    anchor_start=time.monotonic();proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    anchor_seconds=time.monotonic()-anchor_start
    original=export_native_bundle(core)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED' or proof.get('anchor')!=original['original']:
        raise RuntimeError('Exact full runtime anchor preflight required')
    if original['original']['role_vsa_sha']!=operator_sha256() or original['original']['binding_slice']!=[128,384]:
        raise ValueError('Incompatible role binding geometry')
    tick=core.chemistry.tick
    model=GroupedExternalCortex.from_cortex(core.moe_cortex,groups=config.groups,recurrent_backend='composed').to(device)
    head=ReducedMeshReadout(core.moe_cortex.synaptic_mesh,core.spiking_language_loop,groups=config.groups).to(device)
    table=_table(core,device)
    inverse=torch.empty(VOCAB,device=device,dtype=torch.long);inverse[torch.tensor(ids,device=device)]=torch.arange(VOCAB,device=device)
    enc=getattr(core.vsa_encoder,'encode_token_id',None)
    train=TraceBatchStream(corpus,'train',config,enc,keys=choice);dev=TraceBatchStream(corpus,'dev',config,enc)
    raw_cfg=replace(config,annotated_input=False)
    raw_dev=TraceBatchStream(corpus,'dev',raw_cfg) if config.annotated_input else None
    traces,cal_counts,exposure_counts=_calibration(calibration,original,corpus,device,config)
    # Any VSA/corpus capture mutation invalidates this exact source, not a new anchor.
    if export_native_bundle(core)['export_sha256']!=original['export_sha256']:
        raise RuntimeError('Source changed during trace compilation')
    dyn=list(model.parameters())+[head.zone_logits,head.rec_logits]
    if config.scope=='decoder_only':
        for p in dyn:p.requires_grad_(False)
        opt=None
    else:opt=torch.optim.AdamW(dyn,lr=config.dynamics_lr,weight_decay=0.)
    if config.scope=='dynamics_only':head.projector.requires_grad_(False)
    before=_evaluate(model,head,table,dev,device,inverse,config,eos_column)
    raw_before=_evaluate(model,head,table,raw_dev,device,inverse,raw_cfg,eos_column) if raw_dev else None
    emit({'stage':'trace_dev_before',**before})
    started=time.monotonic();attempted=accepted=eventful=updates=skipped=role_pos=role_event=0
    eos_updates={CONTINUE:0,STOP:0}
    used_exposure=[0]*len(core.moe_cortex.columns);alignment_updates=0
    for epoch in range(config.epochs):
        for batch in train.iter(epoch):
            if attempted>=config.max_positions or time.monotonic()-started>=config.max_seconds:break
            read,events,y,m,foil,fm,present=_read(model,head,table,batch,device)
            m=_trim_mask(m,config.max_positions-attempted);n=int(m.sum())
            if not n:continue
            frac=attempted/max(1,config.max_positions-1)
            scale=config.scale_start+(config.scale_end-config.scale_start)*min(1.,frac)
            attempted+=n;ne=int((events&m).sum())
            if present is not None:role_pos+=int((present&m).sum());role_event+=int((present&m&events).sum())
            if not ne:skipped+=1;continue
            if opt:opt.zero_grad(set_to_none=True)
            head.projector.grad=None
            yy=inverse[y];ff=inverse[foil]
            loss=mixed_role_geometry_loss(read,head.projector,yy,valid=m,eventful=events,scale=scale,raw_weight=config.raw_weight,
                  foils=ff,foil_mask=fm,margin=config.margin,margin_weight=config.margin_weight,chunk=config.chunk)
            cls=None
            if config.eos_enabled:
                cls=batch[8].to(device)[m]
                loss=loss+eos_rank_margin(read[m],head.projector,yy[m],cls,events[m],
                    eos_column=eos_column,continue_weight=config.eos_continue_weight,stop_weight=config.eos_stop_weight,
                    margin=config.eos_margin,chunk=config.chunk)
            used_alignment=False;step_exposure=None
            if traces and config.alignment_weight and (updates+skipped)%config.alignment_interval==0:
                aff,observed,rates,trace,present,exposure=traces[((updates+skipped)//config.alignment_interval)%len(traces)]
                act,route=model(aff[None]);aligned,_,_=head.features(act,route,aff[None],role_trace=trace,role_present=present)
                z,width=original['original']['topology']
                rate_target=rates.reshape(len(aff),z,width//config.groups,config.groups).mean(2)
                used_alignment=True;step_exposure=exposure
                loss=loss+config.alignment_weight*(torch.nn.functional.mse_loss(aligned[0].float(),observed)+balanced_zone_mse(act[0],rate_target,exposed=exposure))
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite external loss')
            loss.backward()
            ps=([head.projector] if config.scope!='dynamics_only' else [])+(dyn if opt else [])
            norm=torch.nn.utils.clip_grad_norm_(ps,1.)
            if not torch.isfinite(norm) or float(norm)==0:skipped+=1;continue
            # Tangent step is computed before any dynamics update, so invalid
            # projector geometry cannot silently partially update this batch.
            proposal=projector_tangent_step(head.projector,head.projector.grad,learning_rate=config.decoder_lr) if config.scope!='dynamics_only' else None
            if opt:opt.step()
            if proposal is not None:
                with torch.no_grad():head.projector.copy_(proposal)
            accepted+=n;eventful+=ne;updates+=1
            if used_alignment:
                alignment_updates+=1
                if step_exposure is not None:
                    used_exposure=[a+int(b) for a,b in zip(used_exposure,step_exposure.sum(0).tolist())]
            if cls is not None:
                for k in eos_updates:eos_updates[k]+=int(((cls==k)&events[m]).sum())
            if core.chemistry.tick!=tick:raise RuntimeError('Paused source advanced')
            if updates==1 or updates%50==0:emit({'stage':'trace_fit','attempted':attempted,'accepted':accepted,'eventful':eventful,'scale':scale,'loss':float(loss.detach()),'updates':updates})
        if attempted>=config.max_positions or time.monotonic()-started>=config.max_seconds:break
    if device.type=='cuda':torch.cuda.synchronize(device)
    fit_time=time.monotonic()-started
    if not updates:raise RuntimeError('No learning-bearing update')
    if config.strict_exposure and not all(used_exposure):
        raise RuntimeError('Successful alignment updates did not expose every zone')
    if (config.eos_continue_weight and not eos_updates[CONTINUE]) or (config.eos_stop_weight and not eos_updates[STOP]):
        raise RuntimeError('Requested EOS objective class absent from successful eventful updates')
    after=_evaluate(model,head,table,dev,device,inverse,config,eos_column)
    raw_after=_evaluate(model,head,table,raw_dev,device,inverse,raw_cfg,eos_column) if raw_dev else None
    proposed={slot:{name:t.clone() for name,t in weights.items()} for slot,weights in original['weights'].items()}
    if config.scope in ('full','dynamics_only'):
        proposed.update({f'cortex/{z}':w for z,w in model.candidate_slow_weights().items()});proposed.update(head.candidates())
        if config.scope=='dynamics_only':
            proposed['decoder_sll']={k:t.clone() for k,t in original['weights']['decoder_sll'].items()}
    else:proposed['decoder_sll']=head.candidates()['decoder_sll']
    ccl={}
    if protection is not None:
        if config.scope=='decoder_only':raise ValueError('Cortical protection requires a dynamics fit')
        ccl=_protected_lift(core,original,model,proposed,protection)
    # CCL can change full weights within the same coarse constraints; the F1
    # dev metric is measured before lifting and must never be treated as native.
    result=make_native_bundle(original,proposed,learning_rule_id=('trace_first_v3_grouped_bptt_eos_rank' if config.eos_continue_weight or config.eos_stop_weight else 'trace_first_v2_grouped_bptt_tangent_sgd'),live_refinement_mode='chemistry_gain_only')
    if export_native_bundle(core)['export_sha256']!=original['export_sha256']:
        raise RuntimeError('Source receiver drifted during external fit')
    changed=[slot for slot in proposed if data_sha256(proposed[slot])!=data_sha256(original['weights'][slot])]
    report={'stage':'trace_fit_complete','status':'NOT_ACCEPTED','scope':config.scope,
        'feature_provenance':'approximate grouped token dynamics; no physical tick bins',
        'input_mode':'annotated_oracle_input' if config.annotated_input else 'raw_text_only',
        'anchor_verified':True,'original_runtime_sha256':original['original']['runtime_sha256'],
        'before':before,'after':after,'raw_text_control':{'before':raw_before,'after':raw_after} if raw_dev else None,
        'calibration_active_steps_per_zone':cal_counts,'calibration_positions':sum(len(t[0]) for t in traces),
        'calibration_zones_observed':sum(n>0 for n in (cal_counts if exposure_counts is None else exposure_counts)),'calibration_provenance':'caller-supplied train-only anchor capture, not independently verified',
        'attempted_positions':attempted,'accepted_batch_positions':accepted,
        'accepted_eventful_positions':eventful,'updates':updates,'skipped_batches':skipped,
        'role_scored_positions':role_pos,'role_eventful_positions':role_event,'train_unavailable_annotations':train.annotated_skipped,
        'dev_unavailable_annotations':dev.annotated_skipped,'fit_seconds':fit_time,'attempted_positions_per_second':attempted/max(fit_time,1e-9),
        'accepted_eventful_positions_per_second':eventful/max(fit_time,1e-9),'anchor_preflight_seconds':anchor_seconds,
        'total_seconds':time.monotonic()-total_start,'actual_native_ticks':0,'x':None,
        'retention_tested':False,'assimilation_claimed':False,'changed_slots':changed,'protected_lift':ccl,'all_cortical_paths_have_requested_constraints':len(ccl)==3*len(core.moe_cortex.columns),
        'protection_claim':'frozen linear constraints only; not live retention','corpus_records_sha256':corpus.manifest['records_sha256'],
        'reserve_evaluated':False,'curriculum':selection_receipt,'scale_start':config.scale_start,'scale_end':config.scale_end,'last_attempted_scale':scale,'raw_weight':config.raw_weight}
    if config.eos_enabled:report['eos_training']={'native_token_id':core.eos_token_id,'column':eos_column,
        'continue_eventful_update_positions':eos_updates[CONTINUE],'stop_eventful_update_positions':eos_updates[STOP],
        'continue_weight':config.eos_continue_weight,'stop_weight':config.eos_stop_weight,
        'inference_modified':False}
    report['trim_trailing_pad']=config.trim_trailing_pad
    report['rank_cache_bytes']=config.rank_cache_bytes
    report['calibration_exposed_steps_per_zone']=exposure_counts
    report['calibration_alignment_updates']=alignment_updates
    report['calibration_used_exposure_steps_per_zone']=used_exposure if config.strict_exposure else None
    report['calibration_physical_capture_sha256']=None if calibration is None else calibration.get('physical_capture_sha256')
    report['calibration_reduction']=None if calibration is None else calibration.get('reduction')
    report['calibration_zones_with_spikes']=sum(n>0 for n in cal_counts)
    report['strict_exposure']=config.strict_exposure
    report['decoder_frozen_during_fit']=config.scope=='dynamics_only'
    emit(report);return original,result,report

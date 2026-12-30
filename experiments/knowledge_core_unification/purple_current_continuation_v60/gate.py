"""Experimental native continuation authorization. No answer lookup or output authority.
Read source, independent fact, observed edge and native prefix validity; retain no trace.
"""
from dataclasses import dataclass
import contextlib, functools, hashlib, inspect, json, os, sys, threading
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from reader import ReadLease, Decision
import relation_token as rt
from relation_token import NativeTokenScope, TokenFrame
from relation_query import RelationQuery, req
from relation_writer import RelationWriter
from scoped_writer import hook
from ziwago.organism.evaluation_ownership import require_evaluation_access

@dataclass(frozen=True)
class Result:
    admitted:bool
    reason:str

def deny(reason):return Result(False,reason)
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_pins(repo):
    pins=json.loads(Path(__file__).with_name('source_pins.json').read_text())
    for name,expected in pins['files'].items():
        path=Path(repo)/name
        if file_sha(path)!=expected:raise RuntimeError('source pin mismatch: '+name)
        module_name=name[:-3].replace('/','.') if name.startswith('ziwago/') else path.stem
        module=sys.modules.get(module_name)
        if module is not None and Path(module.__file__).resolve()!=path.resolve():
            raise RuntimeError('imported helper differs from pinned repository: '+name)

class SourceBoundary:
    """One exact source selection and prefix witness, only one retry attempt.
    A fixture may exercise this component with actual native Readout registrations;
    the installed experimental scope additionally binds exact live TokenFrame.
    """
    def __init__(self,core,query,frame,syntax_query,syntax_context):
        if type(query) not in (RelationQuery,ContinuationRelationQuery) or type(frame)is not TokenFrame:
            raise ValueError('pinned query/token frame required')
        if type(query.writer)is not RelationWriter or core is not query.core:
            raise ValueError('foreign native owner')
        self.core=core; self.query=query; self.frame=frame; self.syntax=syntax_query
        self.syntax_sha=data_sha256(syntax_query);self.context=syntax_context
        self.lease=query.lease; self.event=query.event;self.receipt=query.receipt
        self.selected=query.selected;self.proposal=frame.proposal
        self.owner=(os.getpid(),threading.get_ident());self.used=False
    def _row(self):
        q=self.query;w=q.writer;f=self.frame
        if self.owner!=(os.getpid(),threading.get_ident()):return None
        if q.core is not self.core or w.core()is not self.core or q.ro is not w.ro:return None
        if q.lease is not self.lease or type(self.lease)is not ReadLease:return None
        if q.event is not self.event or q.receipt is not self.receipt or w.current_event is not self.event or w.current_receipt is not self.receipt:return None
        if self.event is None or self.receipt is None or q.source_scope is None:return None
        if q.selected is not self.selected or type(self.selected)is not Decision or not self.selected.authority or self.selected.execution_permitted or self.selected.receipt is None:return None
        if data_sha256(f.q)!=f.q_sha or f.q is not self.selected.vector or f.source_id!=self.event.source_id:return None
        if f.proposal is not self.proposal or self.proposal is None or self.proposal.authority or self.proposal.execution_permitted:return None
        if q.source_scope.resolve_selected(self.core,f.q)is not self.proposal or not q.source_scope.validate_current(self.core,self.proposal):return None
        if data_sha256(self.syntax)!=self.syntax_sha:return None
        row,_,_=self.lease.resolve(w.ro,self.selected.vector,self.selected.receipt)
        return row if type(row)is int and row==self.selected.receipt.row else None
    def authorize(self):
        if self.used:return deny('BOUNDARY_REPLAY')
        self.used=True
        f=self.frame;q=self.query;w=q.writer;p=None
        if type(f.pos)is not int or f.pos<1 or type(f.prefix)is not tuple or len(f.prefix)!=f.pos:
            return deny('NO_OBSERVED_CONTINUATION')
        if type(self.context)is not dict or self.context.get('trace_status')!='unique':
            return deny('NO_CURRENT_NATIVE_PREFIX_CONTEXT')
        try:
            row=self._row()
            if row is None:return deny('NO_CURRENT_SOURCE_ROW')
            if self.context.get('pole_idx')!=row:return deny('CONTEXT_ROW_MISMATCH')
            status,p=w.qualify_fact(self.event.source_id)
            if p is None:return deny('FACT_'+status)
            if status!='QUALIFIED' or not w.current_fact(self.event.source_id,p):return deny('FACT_STALE')
            cue=w.cues.get(self.event.source_id)
            if cue is None:return deny('NO_CURRENT_CUE')
            edge=w.index.read(w.ro,cue,self.lease,self.selected)
            if edge.status!='OBSERVED' or edge.row!=row:return deny('EDGE_'+edge.status)
            # Native FactReadScope authenticates prior committed prefix itself.
            # Returns a trace internally; adapter consumes ONLY status,row,reason.
            with w.fact_bank.read_scope(w.ro,self.lease) as fr:
                ctx=fr.apical_context(cue,self.selected,self.syntax,prefix=f.prefix,pos=f.pos)
                status=ctx.get('trace_status');matched=ctx.get('pole_idx')==row
                reason=ctx.get('reason')
                ctx=None
                if status!='unique' or not matched or reason!='current_observed_fact_native_trace':
                    return deny('PREFIX_OR_TRACE_REFUSED')
            if self._row()!=row or not w.current_fact(self.event.source_id,p):
                return deny('STALE_AFTER_NATIVE_PREFIX_READ')
            edge=w.index.read(w.ro,cue,self.lease,self.selected)
            if edge.status!='OBSERVED' or edge.row!=row:return deny('EDGE_CHANGED')
            if self._row()!=row or not w.current_fact(self.event.source_id,p):
                return deny('STALE_AFTER_EDGE_READ')
            return Result(True,'CURRENT_SOURCE_FACT_EDGE_PREFIX')
        except (RuntimeError,ValueError,TypeError,AttributeError,KeyError,IndexError):
            return deny('INVALID_OR_OBSOLETE_NATIVE_AUTHORITY')
        finally:
            if p is not None:w.fact_registry.release(p)

# Exact Flat window body is pinned and reproduced below with ONE added gate
# before continuing the existing loop. No second call/onset, no extra cap.
# Scope uses only already observed masks/current phase/real clock.
def guard_window(core, x, *, concepts,cortical_learning,hippocampal_learning,
                 dwell_value_signal,min_dwell,extra_windows,authorize,emit):
    if type(extra_windows)is not int or extra_windows not in(0,1):
        raise ValueError('P60 fixed existing cap 0/1')
    if cortical_learning is not False or (hippocampal_learning is not False and hippocampal_learning is not None):
        raise ValueError('experimental read-only window required')
    if hippocampal_learning is None:
        if type(core)is not Flat or getattr(core,'learning_enabled',None)is not False or getattr(core,'_evaluation_depth',0)<1:
            raise ValueError('None hippocampal override allowed only in native frozen evaluation')
        require_evaluation_access(core)
    if extra_windows==0:
        return Flat._present_language_window(core,x,concepts=concepts,cortical_learning=cortical_learning,
            hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=0)
    return _guarded_present(core,x,concepts=concepts,cortical_learning=cortical_learning,
        hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,
        extra_windows=extra_windows,authorize=authorize,emit=emit)

import copy
from ziwago.cortex.afferent_delivery import recovery_window
def _guarded_present(self, x, *, concepts, cortical_learning,
                             hippocampal_learning, dwell_value_signal,
                             min_dwell, extra_windows, authorize, emit):
    """One onset per token, bounded physical continuation, one decoder read."""
    life = self._require_life()
    full = getattr(life.cfg, "language_full_window", False)
    options = dict(concepts=concepts, plastic_override=cortical_learning,
                   hippocampal_learning_override=hippocampal_learning,
                   dwell_value_signal=dwell_value_signal,
                   dwell_min_ticks=int(life.cfg.ticks_per_token) if full else min_dwell)
    if (extra_windows and full and cortical_learning is False and
            getattr(self.spiking_language_loop, "stop_on_zonal_event", False)):
        options["stop_on_zonal_event"] = True
    if not extra_windows:
        return life.present(self, x, **options)
    windows, reports = [], []
    for attempt in range(extra_windows + 1):
        # Bounded recovery owns this budget. Do not stack refractory retries.
        with recovery_window(self, attempt, cortical_learning, last=attempt == extra_windows):
            result = life.present(self, x, **options, token_event_at_start=attempt == 0,
                                  dwell_refractory_continuation=False)
        frames = tuple(getattr(result, "zone_event_frames", ()))
        masks = [self.spiking_language_loop._final_zonal_source_mask(frame)
                 for frame in frames if getattr(frame, "mesh_activity", None) is not None]
        observed = [mask for mask in masks if isinstance(mask, torch.Tensor)]
        event = any(bool(mask.any()) for mask in observed)
        reports.append(dict(window=attempt, actual_ticks=len(frames), final_zonal_event=event))
        if full:
            windows.append(result)
        if event or not observed or str(self.chemistry.phase) != "awake":
            break
        if attempt < extra_windows:
            decision=authorize(tuple(frames))
            emit(dict(stage="p60_retry_admission",attempt=attempt,eventful=event,
                      actual_ticks=len(frames),admitted=decision.admitted,reason=decision.reason))
            if not decision.admitted:
                break
    output = copy.copy(result)
    total = sum(row["actual_ticks"] for row in reports)
    report = dict(getattr(result, "dwell_telemetry", {}) or {})
    report.update(recovery_windows=reports, recovery_extra_windows_used=len(reports) - 1,
                  recovery_total_ticks=total)
    if full and len(windows) > 1:
        output.zone_event_frames = tuple(f for w in windows for f in w.zone_event_frames)
        output.spike_count_window = torch.cat([w.spike_count_window for w in windows], dim=0)
        # Each window's expert list is the union of its observed physical
        # ticks (Integrated.present), not just its last route. Reconcile
        # that union across recovery windows as well: otherwise an earlier
        # zone can have a nonzero averaged gate and a recorded physical
        # event but disappear from the receipt, rejecting replay credit.
        # Lightweight legacy probe objects may omit the named expert list.
        if all(hasattr(w, "active_expert_ids") and hasattr(w, "active_expert_names")
               for w in windows):
            experts = {cid: name for w in windows
                       for cid, name in zip(w.active_expert_ids, w.active_expert_names, strict=True)}
            output.active_expert_ids = sorted(experts)
            output.active_expert_names = [experts[cid] for cid in output.active_expert_ids]
        # Each physical window returned tick means. Preserve the final
        # instantaneous state and aggregate only the temporal summaries.
        for field in ("combined_spikes", "combined_l5_drive", "combined_formal_l5_drive",
                      "gating_weights"):
            if total and all(isinstance(getattr(w, field, None), torch.Tensor) for w in windows):
                setattr(output, field, sum(getattr(w, field) * len(w.zone_event_frames)
                                           for w in windows) / total)
        report["actual_ticks"] = total
    output.dwell_telemetry = report
    return output

class CommittedPath:
    """Only real preceding native event receipt from the current free call.
    Actual EOS is a closed stream, not an expected target or desired length.
    No expected IDs or score lookup.
    """
    def __init__(self):self.active=False;self.previous=None
    def begin(self):
        if self.active:raise RuntimeError('nested continuation generation')
        self.active=True;self.previous=None
    def end(self):self.active=False;self.previous=None
    def observe(self,row):
        if not self.active or row.get('stage')!='relation_token_result':return
        self.previous={k:row.get(k) for k in ('eventful','source','pos','prefix','raw_winner','clock_after')}
    def matches(self,frame):
        p=self.previous
        return bool(self.active and p is not None and p['eventful'] is True and p['source']==frame.source_id
            and type(p['pos'])is int and p['pos']==frame.pos-1 and type(p['prefix']) is list
            and type(p['raw_winner'])is int and 0<=p['raw_winner']<50256
            and tuple(p['prefix'])+(p['raw_winner'],)==frame.prefix
            and type(p['clock_after'])is int and p['clock_after']==frame.clock)

@contextlib.contextmanager
def scoped_continuation(token:NativeTokenScope):
    """Use INSIDE the exact active NativeTokenScope.scope, never as default.
    Captures real syntax invocation and current token frame; no expected/target IDs.
    A caller must use an authentic free-generation native query scope.
    """
    if type(token)is not NativeTokenScope or not token.active or token.mode!='fact':
        raise ValueError('active fact-mode exact native token scope required')
    core=token.core()
    if type(core)is not Flat or getattr(core,'learning_enabled',None)is not False or getattr(core,'_evaluation_depth',0)<1:
        raise ValueError('exact Flat read-only evaluation owner required')
    require_evaluation_access(core)
    token._owner(core)
    old_apical=core._language_apical_context
    old_generate=core.pure_neural_generate_response
    old_emit=token.emit;path=CommittedPath()
    @functools.wraps(old_generate)
    def generate(*args,**kw):
        if kw.get('beam_width')!=1 or kw.get('branch_factor')!=1 or kw.get('use_ngrams') is not False or kw.get('enable_multi_hop') is not False or kw.get('query_preparation_mode')!='native':
            raise ValueError('explicit single-path actual native free generation required')
        path.begin()
        try:return old_generate(*args,**kw)
        finally:path.end()
    def observed(row):
        path.observe(row)
        old_emit(row)
    # Hook context only in this experimental owner, restored on unwind.
    pending=None
    def apical(syntax_query):
        nonlocal pending
        frame=token._check(core);ctx=old_apical(syntax_query)
        pending=SourceBoundary(core,token.controller,frame,syntax_query,ctx)
        return ctx
    def window(x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
        frame=token._check(core)
        if type(extra_windows)is not int or extra_windows not in(0,1):
            raise ValueError('P60 fixed existing cap 0/1')
        # Scope of treatment is the CONTINUATION only. Earlier onset policy
        # remains the same existing stock cap in both paired controls.
        if frame.pos==0:
            return Flat._present_language_window(core,x,concepts=concepts,cortical_learning=cortical_learning,
                hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
        before=int(core.chemistry.tick)
        def authorize(frames):
            if not path.matches(frame):return deny('NO_EXACT_PRIOR_NATIVE_COMMIT')
            if pending is None or pending.frame is not frame or token.issued is not pending.context:
                return deny('NO_BOUND_NATIVE_PREFIX_CONTEXT')
            try:
                now=int(core.chemistry.tick)
                if token._check(core)is not frame or now<=before or [z.tick_id for z in frames]!=list(range(before+1,now+1)):
                    return deny('STALE_TOKEN_OR_CLOCK')
            except (RuntimeError,ValueError):return deny('STALE_TOKEN_OR_CLOCK')
            return pending.authorize()
        return guard_window(core,x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,
                            dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows,authorize=authorize,emit=lambda row:token.emit(dict(row,pos=frame.pos,source=frame.source_id,clock_before=before,clock_at_admission=int(core.chemistry.tick))))
    with hook(core,'pure_neural_generate_response',generate),hook(token,'emit',observed),hook(core,'_language_apical_context',apical),hook(core,'_present_language_window',window):
        yield

class ContinuationRelationQuery(RelationQuery):
 """Experimental per-query receiver; exact relation scope plus one read-only continuation hook."""
 @contextlib.contextmanager
 def scope(self,training=False):
  core=self.core;ro=self.ro;self.writer._check(core)
  req(getattr(core,"ca3_contrast_memory",None)is None,"competing CA3 transport")
  old_prepare=core._prepare_language_query;old_batch=ro.imprint_response_batch_vectorized
  def prepare(prompt,q_raw,*args,**kw):
   self.begin(prompt,training)
   req(kw.get("query_preparation_mode","native")=="native"and not kw.get("enable_multi_hop",False),"unsupported query route")
   # Actual fallback clone may be installed by the outer native training observer
   # after this scope begins. Bind current actual clause callable at invocation.
   actual_clause=core.compute_clause_attractor_poles
   def clause(*a,**k):return invoke_clause(actual_clause,*a,**k)
   with hook(core,"compute_clause_attractor_poles",functools.wraps(actual_clause)(clause)):
    result=old_prepare(prompt,q_raw,*args,**kw)
   req(len(result[1])==1,"unsupported native multi-pole result");return result
  def invoke_clause(actual_clause,*a,**kw):
   req(not self.in_clause and self.lease is not None,"actual relation clause phase")
   self.in_clause=True;old_stim=core.compute_stimulus_vec64
   def stimulus(ids):
    y=old_stim(ids)
    if self.source_scope is not None:self.clauses.append(self.source_scope.capture_clause(core,ids,y))
    return y
   try:
    with hook(core,"compute_stimulus_vec64",functools.wraps(old_stim)(stimulus)):return actual_clause(*a,**kw)
   finally:self.in_clause=False
  def batch(*a,**kw):self.end_query();return old_batch(*a,**kw)
  def forbidden(*a,**kw):raise RuntimeError("unscoped global CA3 row or multihop")
  token=rt.NativeTokenScope(core,self,self.mode,self.emit)
  # Emit handler follows original panel's temporary query.emit replacement.
  token.emit=lambda r:self.emit(r)
  try:
   with contextlib.ExitStack()as stack:
    stack.enter_context(hook(core,"_prepare_language_query",functools.wraps(old_prepare)(prepare)))
    stack.enter_context(hook(ro,"clean_up_stimulus_in_ca3_attractor",self.cleanup))
    stack.enter_context(hook(core,"_record_pole_telemetry_from_vectors",self.telemetry))
    stack.enter_context(hook(ro,"resolve_episode_pole",forbidden));stack.enter_context(hook(ro,"discover_second_hop_ca3_pole",forbidden))
    if training:stack.enter_context(hook(ro,"imprint_response_batch_vectorized",functools.wraps(old_batch)(batch)))
    stack.enter_context(token.scope())
    if not training and self.mode=="fact":stack.enter_context(scoped_continuation(token))
    yield
  finally:self.end_query()

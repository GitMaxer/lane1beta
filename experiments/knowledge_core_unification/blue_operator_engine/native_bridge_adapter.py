"""Opt-in native read-side lifecycle adapter for one PreparedModelHandle.

No native monkeypatch, no knowledge/evidence authority, no scores, no physical
state or tick caching. The host supplies actual query/owner/physical epoch,
position, clock and physical frame provenance from a single-path native
port; this adapter cannot authenticate hardware. It caches only the existing
PreparedSession's immutable unweighted page feature@memory. HKBQueryLease
already owns a separate evidence-bound numerical session: use that *instead*
of this numeric adapter for an evidence-bound HKB route. NativeDistributionGuard
can be composed with its invalidate callback, never stack two numerical caches.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .engine import KnowledgeFrame
from .query_session import PreparedModelHandle,PreparedSession,PreparedGeneration,StaleSession,_query


class NativeLifecycleRefused(RuntimeError):pass
class NativeBridgeRefused(RuntimeError):pass


@dataclass
class _Distribution:
    position:int
    start_tick:int
    reads:int=0


@dataclass
class _QueryState:
    owner:object
    epoch:object
    onset:object
    query:bytes
    frame_identity:str
    generation:object
    next_position:int
    next_tick:int
    dist:_Distribution|None=None
    blocked:bool=False
    reason:str|None=None


class NativeDistributionGuard:
    """Explicit host event continuity, independent of any numerical cache.

    Call begin at trusted *first distribution onset after query preparation*.
    Between actual distributions, positions increment exactly and previous
    actual end clock equals next begin clock. The bridge callback is at the
    current distribution's begin clock, at most once. end must supply actual
    contiguous returned physical frame IDs and explicit bridge_expected flag.
    A known nonbridge distribution (expected=False, zero callbacks) is valid;
    an unobserved skip, unexpected/multiple callback or gap invalidates. The
    host must invalidate on rollback, training, unknown history or rebind;
    missing host events cannot be independently detected. After invalidation
    the current query cannot rearm. A later query requires a distinct onset
    and fresh physical epoch (identity, not equality). No ownership proof
    or authority to run physical work is created by this guard.
    """
    def __init__(self,on_invalidate:Callable[[str],None]|None=None):
        if on_invalidate is not None and not callable(on_invalidate):raise ValueError('invalidation callback required')
        self._on_invalidate=on_invalidate;self._q=None
        self._last_onset=None;self._last_epoch=None;self._blocked_epoch=None
        self.last_reason=None;self.invalidations=0
    @property
    def active(self):return self._q is not None
    @property
    def qualified(self):return self._q is not None and not self._q.blocked
    @property
    def reason(self):return self._q.reason if self._q is not None and self._q.blocked else self.last_reason
    def _notify(self,reason):
        if self._on_invalidate is not None:self._on_invalidate(reason)
    def invalidate(self,reason):
        if not isinstance(reason,str)or not reason:raise ValueError('explicit invalidation reason required')
        q=self._q;self.last_reason=reason
        if q is not None:
            self._blocked_epoch=q.epoch
            if not q.blocked:
                q.blocked=True;q.reason=reason;self.invalidations+=1
        elif self._last_epoch is not None:self._blocked_epoch=self._last_epoch
        self._notify(reason)
        return False
    def begin_query(self,*,owner,physical_epoch,onset,query,frame,generation,tick):
        if self._q is not None:
            self.invalidate('attempt to rearm active/invalidated query');raise NativeLifecycleRefused('end prior query before trusted new onset')
        if (owner is None or physical_epoch is None or onset is None or generation is None or
                not isinstance(frame,KnowledgeFrame)or type(tick)!=int or tick<0):
            raise NativeLifecycleRefused('explicit owner/epoch/onset/frame/generation and first distribution clock required')
        q=_query(query)
        if onset is self._last_onset:raise NativeLifecycleRefused('reused query onset identity')
        if physical_epoch is self._blocked_epoch:raise NativeLifecycleRefused('fresh physical epoch required after invalidation')
        self._q=_QueryState(owner,physical_epoch,onset,q,frame.identity,generation,0,tick)
        self.last_reason=None
        return True
    def _pins(self,owner,physical_epoch,onset,query,frame,generation):
        q=self._q
        if q is None:self.last_reason='no trusted active query';return False
        if q.blocked:return False
        if owner is not q.owner or physical_epoch is not q.epoch or onset is not q.onset:
            return self.invalidate('owner/physical epoch/onset identity changed')
        if generation is not q.generation:return self.invalidate('model generation changed')
        try:exact=_query(query)
        except ValueError:return self.invalidate('invalid exact query identity')
        if exact!=q.query or not isinstance(frame,KnowledgeFrame)or frame.identity!=q.frame_identity:
            return self.invalidate('query/source frame changed')
        return True
    def begin_distribution(self,*,owner,physical_epoch,onset,query,frame,generation,position,tick):
        if not self._pins(owner,physical_epoch,onset,query,frame,generation):return False
        q=self._q
        if q.dist is not None:return self.invalidate('nested/missing distribution end')
        if type(position)!=int or position!=q.next_position or type(tick)!=int or tick!=q.next_tick:
            return self.invalidate('unknown/nonmonotonic distribution position or clock gap')
        q.dist=_Distribution(position,tick);return True
    def note_bridge(self,*,owner,physical_epoch,onset,query,frame,generation,position,tick):
        if not self._pins(owner,physical_epoch,onset,query,frame,generation):return False
        d=self._q.dist
        if d is None or type(position)!=int or position!=d.position or type(tick)!=int or tick!=d.start_tick:
            return self.invalidate('bridge outside exact distribution at onset clock')
        if d.reads!=0:return self.invalidate('multiple numerical bridge callbacks per distribution')
        d.reads=1;return True
    def end_distribution(self,*,owner,physical_epoch,onset,query,frame,generation,position,tick_after,physical_frame_ticks,bridge_expected):
        if not self._pins(owner,physical_epoch,onset,query,frame,generation):return False
        q=self._q;d=q.dist
        if d is None or type(position)!=int or position!=d.position:return self.invalidate('unknown/missing distribution begin')
        if (type(tick_after)!=int or tick_after<=d.start_tick or type(bridge_expected)!=bool or
            not isinstance(physical_frame_ticks,(list,tuple))or any(type(t)!=int for t in physical_frame_ticks)):
            return self.invalidate('invalid actual physical clock/frame provenance')
        # Avoid generating an unbounded interval from malformed caller tick.
        if len(physical_frame_ticks)!=tick_after-d.start_tick or any(t!=d.start_tick+i+1 for i,t in enumerate(physical_frame_ticks)):
            return self.invalidate('unknown/noncontiguous physical frame history')
        if d.reads!=int(bridge_expected):return self.invalidate('missing/unexpected bridge callback')
        q.next_position=position+1;q.next_tick=tick_after;q.dist=None;return True
    def end_query(self):
        q=self._q
        if q is not None:
            if q.dist is not None and not q.blocked:self.invalidate('query ended with incomplete distribution')
            self._last_onset=q.onset;self._last_epoch=q.epoch
            self._q=None
        self._notify('query ended')


@dataclass(frozen=True)
class NativeBridgeAccess:
    # Returned to the current caller only, not retained in the adapter.
    resolution:object
    path:str
    reason:str|None
    @property
    def values(self):return self.resolution.values
    @property
    def costs(self):return self.resolution.costs
    @property
    def selected(self):return self.resolution.selected


class NativePreparedBridgeAdapter:
    """One numerical cache for one detached prepared reader, disabled by default.

    Valid lifecycle + current exact frozen model: PreparedSession. A lifecycle
    fault/disabled path with a still-current model and valid frame/gate:
    strongest exact uncached PreparedResonator.read(trace=False); no rearm.
    Stale generation/structure or invalid inputs: explicit refusal, no stale
    numerical fallback. This does not bypass HKB evidence admission; when
    a BoundOperatorReader/HKBQueryLease owns the numerical session, compose
    NativeDistributionGuard with its invalidate callback instead.
    """
    def __init__(self,model,*,enabled=False,payload_cap=96):
        if not isinstance(model,PreparedModelHandle)or type(enabled)!=bool or type(payload_cap)!=int or payload_cap<0:
            raise ValueError('explicit prepared model and opt-in bounded payload required')
        self._model=model;self._generation=model.generation;self._reader=self._generation._source;self._enabled=enabled;self._cap=payload_cap
        self._session=None;self.guard=NativeDistributionGuard(self._close)
        self.cached_reads=0;self.uncached_reads=0;self.refusals=0;self.page_hits=0;self.page_misses=0;self.peak_payload=0
    @property
    def generation(self):return self._generation
    @property
    def cached_payload_bytes(self):return 0 if self._session is None else self._session.cached_payload_bytes
    def _close(self,reason):
        if self._session is not None:self._session.close(reason);self._session=None
    def _current(self,generation):
        return generation is self._generation and self._model.generation is self._generation and self._generation.structure_current()
    def _refuse(self,reason):
        self.guard.invalidate(reason);self.refusals+=1;raise NativeBridgeRefused(reason)
    def begin_query(self,**pins):
        if not self._current(pins.get('generation')):self._refuse('stale prepared model; explicit new adapter/model binding required')
        return self.guard.begin_query(**pins)
    def begin_distribution(self,**pins):
        if not self._current(pins.get('generation')):return self.guard.invalidate('stale prepared model at distribution begin')
        return self.guard.begin_distribution(**pins)
    def end_distribution(self,**pins):
        if not self._current(pins.get('generation')):return self.guard.invalidate('stale prepared model at distribution end')
        return self.guard.end_distribution(**pins)
    def invalidate(self,reason):return self.guard.invalidate(reason)
    def end_query(self):self.guard.end_query()
    def _gate(self,frame,g):
        if not isinstance(frame,KnowledgeFrame)or (frame.names,frame.widths)!=(self._generation.names,self._generation.widths):
            self._refuse('invalid prepared frame signature')
        try:
            if np.iscomplexobj(g):self._refuse('complex gate not supported')
            a=np.asarray(g,dtype='<f8')
        except (ValueError,TypeError,OverflowError):self._refuse('invalid independent gate')
        if a.shape!=(len(self._generation.pages),)or not np.isfinite(a).all()or np.any(a<0)or not np.isclose(a.sum(),1,atol=1e-12):
            self._refuse('invalid independent normalized gate')
        # Ephemeral per-call gate snapshot; never retained in the cache.
        return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype='<f8')
    def read_bridge(self,*,owner,physical_epoch,onset,query,frame,generation,position,tick,g):
        if not self._current(generation):self._refuse('stale prepared model; explicit new adapter/model binding required')
        gate=self._gate(frame,g)
        admitted=self.guard.note_bridge(owner=owner,physical_epoch=physical_epoch,onset=onset,query=query,frame=frame,generation=generation,position=position,tick=tick)
        if self._enabled and admitted:
            try:
                if self._session is None:
                    # Distribution guard, not a guessed stride, verifies
                    # exact contiguous physical provenance including known skips.
                    self._session=PreparedSession(self._model,owner,physical_epoch,query,frame,tick,max_payload_bytes=self._cap,cache_nodes=False,require_consecutive=False)
                z=self._session.read(owner,physical_epoch,query,frame,gate,tick,generation)
                self.cached_reads+=1;self.page_hits+=len(z.reused_pages);self.page_misses+=len(z.evaluated_pages)
                self.peak_payload=max(self.peak_payload,z.cached_payload_bytes)
                return NativeBridgeAccess(z,'session',None)
            except StaleSession as e:
                self.guard.invalidate('prepared session refused: '+str(e))
                if not self._current(generation):self._refuse('stale prepared model after numerical session')
            except BaseException:
                self.guard.invalidate('numerical session failed');raise
        # The caller still receives the strongest exact current uncached
        # numerical response; no cached values, scores or state survive.
        try:z=self._reader.read(frame,gate,trace=False)
        except BaseException:
            self.guard.invalidate('uncached numerical read failed');raise
        if not self._current(generation):self._refuse('model changed during uncached numerical read')
        self.uncached_reads+=1
        return NativeBridgeAccess(z,'reference',self.guard.reason if not admitted or self._enabled else 'opt-in cache disabled')
    def callback(self,*,owner,physical_epoch,onset,query,generation,position,tick,observe=None):
        """Optional pure bridge callback accepted by KernelReader.read_selected.

        Host must call begin/end_distribution around its *actual* physical
        distribution. observe may retain receipts outside this adapter; it
        is never invoked by or used for numerical selection.
        """
        if observe is not None and not callable(observe):raise ValueError('optional result observer must be callable')
        def read(frame,g):
            access=self.read_bridge(owner=owner,physical_epoch=physical_epoch,onset=onset,query=query,frame=frame,generation=generation,position=position,tick=tick,g=g)
            if observe is not None:
                try:observe(access)
                except BaseException:
                    self.guard.invalidate('host bridge observer failed');raise
            return access.resolution
        return read
    def stats(self):
        return dict(cached_reads=self.cached_reads,uncached_reads=self.uncached_reads,refusals=self.refusals,page_hits=self.page_hits,page_misses=self.page_misses,
                    peak_payload_bytes=self.peak_payload,current_payload_bytes=self.cached_payload_bytes,invalidations=self.guard.invalidations,last_reason=self.guard.last_reason)

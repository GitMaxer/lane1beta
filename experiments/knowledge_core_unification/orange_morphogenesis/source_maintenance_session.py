"""M443 sequential source-maintenance transaction with irreversible stale epoch.
Reuses static tail map across genuine local encoder updates. Affected frame
references become historical tombstones, not deleted knowledge; even exact
source reversion cannot resurrect them without explicit new qualification.
Live access requires current epoch AND source owner. No native writes.
"""
from bisect import bisect_left
from dataclasses import dataclass
from threading import RLock
import numpy as np
from .hmt_prefix_composer import generation
from .incremental_hmt_tail_refresh import TailRefreshIndex,static_pin
from .direct_hmt_tail_refresh import refresh_direct
from .harmonic_sparse_postings import _freeze
from .ordered_frame_archive import OrderedFrameStore
from .lean_frame_revision import LeanFrameRevision
from .source_maintenance_transaction import source_pin

@dataclass(frozen=True)
class HistoricalFrame:
    frame_id:int
    retired_epoch:int
    source_owner:str
    blob:bytes

@dataclass(frozen=True)
class SessionReceipt:
    epoch:int
    owner:str
    source:str
    active_ids:tuple[int,...]
    retired_ids:tuple[int,...]
    changed_address_rows:int
    execution_permitted:bool=False

class SourceMaintenanceSession:
    def __init__(self,enc,table,frames,*,cache_cells=False):
        self._lock=RLock();g=generation(enc);self._tail=TailRefreshIndex(enc,table,cache_cells=cache_cells);self._store=OrderedFrameStore(table,source_generation=source_pin(g));self._blobs=tuple(frames);self._active=tuple(range(len(self._blobs)));self._history=();self._epoch=0
        self._revision=LeanFrameRevision(self._store,self._blobs,expected_source=self._store.source,expected_owner=self._store.owner)
        if g!=generation(enc):raise ValueError('source changed during initial preparation')
    @property
    def state(self):
        with self._lock:return SessionReceipt(self._epoch,self._store.owner,self._store.source,self._active,tuple(r.frame_id for r in self._history),0)
    @property
    def source_identity(self):
        # Constant-time boundary identity, unlike a full history receipt.
        with self._lock:return self._epoch,self._store.owner,self._store.source
    def _require(self,epoch,owner):
        if type(epoch)is not int or type(owner)is not str or epoch!=self._epoch or owner!=self._store.owner:raise ValueError('current live epoch and source owner required')
    def _active_index(self,frame_id):
        # Active IDs remain sorted by monotone append-before-revision and
        # filtering. Immutable tuple, no additional resident index.
        if type(frame_id)is not int or frame_id<0:raise ValueError('exact nonnegative frame identity required')
        i=bisect_left(self._active,frame_id)
        return i if i<len(self._active) and self._active[i]==frame_id else None
    def decode_active(self,frame_id,*,expected_epoch,expected_owner):
        with self._lock:
            self._require(expected_epoch,expected_owner)
            i=self._active_index(frame_id)
            if i is None:raise ValueError('historical frame is not current')
            return self._store.decode(self._blobs[i],expected_source=self._store.source,expected_owner=self._store.owner)
    def decode_active_batch(self,frame_ids,*,expected_epoch,expected_owner,allow_missing=False):
        """One current-epoch check/lock; all actual frame witnesses still decoded.
        Missing-only policy is explicit; corruption and source errors propagate.
        No partial list returned when any non-missing integrity check fails.
        """
        if type(allow_missing)is not bool or type(frame_ids) not in (tuple,list) or not 1<=len(frame_ids)<=65536:
            raise ValueError('explicit bounded frame batch')
        frame_ids=tuple(frame_ids)
        if not 1<=len(frame_ids)<=65536:raise ValueError('bounded frame batch changed during capture')
        with self._lock:
            self._require(expected_epoch,expected_owner)
            indices=tuple(self._active_index(k) for k in frame_ids)
            if not allow_missing and any(i is None for i in indices):raise ValueError('historical frame is not current')
            return tuple(None if i is None else self._store.decode(self._blobs[i],expected_source=self._store.source,expected_owner=self._store.owner) for i in indices)
    def update(self,enc,*,expected_epoch,expected_owner):
        with self._lock:
            self._require(expected_epoch,expected_owner);g=generation(enc);table,receipt=refresh_direct(self._tail,enc,expected_source=self._tail.source)
            if receipt.source_after!=g:raise ValueError('source advanced')
            store=OrderedFrameStore(table,source_generation=source_pin(g));epoch=self._epoch+1
            if self._revision is not None:
                revision=self._revision.revise(store,expected_new_source=store.source,expected_new_owner=store.owner);survivors=[];blobs=[];retired=[]
                for i,(ident,blob)in enumerate(zip(self._active,revision.rebound)):
                    if blob is None:retired.append(HistoricalFrame(ident,epoch,self._store.owner,self._blobs[i]))
                    else:survivors.append(ident);blobs.append(blob)
            else:survivors=[];blobs=[];retired=[]
            # Static key/window map reused only after exact direct refresh;
            # no user-provided table or generation can substitute for receipt.
            if static_pin(enc)!=self._tail.static or generation(enc)!=g:raise ValueError('static or dynamic source changed during transaction')
            nxt=object.__new__(TailRefreshIndex)
            for k in ('static','rows','keys','inverse','cells'):setattr(nxt,k,getattr(self._tail,k))
            nxt.source=g;nxt.weights=_freeze(enc.hashed_sdr.micro_weights.detach().cpu().contiguous().numpy());nxt.table=table;nxt._sealed=True
            nextrev=LeanFrameRevision(store,tuple(blobs),expected_source=store.source,expected_owner=store.owner)if blobs else None
            if generation(enc)!=g:raise ValueError('source changed during next epoch preparation')
            self._tail=nxt;self._store=store;self._active=tuple(survivors);self._blobs=tuple(blobs);self._history=self._history+tuple(retired);self._revision=nextrev;self._epoch=epoch
            return SessionReceipt(epoch,store.owner,store.source,self._active,tuple(r.frame_id for r in retired),receipt.actual_changed_address_rows)
    def snapshot(self):
        with self._lock:return self.state,self._tail.table,self._blobs,self._history

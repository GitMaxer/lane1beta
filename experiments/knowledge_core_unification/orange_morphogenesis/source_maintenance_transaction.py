"""M442 source-current atomic maintenance: direct HMT refresh + lean frame rebind.
Both new codebook and unaffected frame generations are prepared together;
no partially published state if the encoder changes or exact static identity
fails. Caller owns exclusive encoder; this returns a detached transaction,
not an applied native or production change.
"""
from dataclasses import dataclass
from hashlib import sha256
from .hmt_prefix_composer import generation
from .incremental_hmt_tail_refresh import TailRefreshIndex
from .direct_hmt_tail_refresh import refresh_direct,DirectTailReceipt
from .ordered_frame_archive import OrderedFrameStore
from .lean_frame_revision import LeanFrameRevision
from .frame_revision_index import RevisionResult

def source_pin(g):return sha256(repr(g).encode()).hexdigest()
@dataclass(frozen=True)
class MaintenanceResult:
    table:object
    store:OrderedFrameStore
    addresses:DirectTailReceipt
    frames:RevisionResult
    execution_permitted:bool=False

class PreparedSourceMaintenance:
    def __init__(self,encoder,table,frames,*,cache_cells=False):
        g=generation(encoder);self.tail=TailRefreshIndex(encoder,table,cache_cells=cache_cells);self.store=OrderedFrameStore(table,source_generation=source_pin(g));self.revision=LeanFrameRevision(self.store,frames,expected_source=self.store.source,expected_owner=self.store.owner)
        if g!=generation(encoder)or self.tail.source!=g:raise ValueError('source changed during maintenance preparation')
    def refresh(self,encoder,*,expected_old_owner):
        if expected_old_owner!=self.store.owner:raise ValueError('current exact old ordered owner required')
        g=generation(encoder);table,addresses=refresh_direct(self.tail,encoder,expected_source=self.tail.source)
        if addresses.source_after!=g:raise ValueError('native source changed during codebook refresh')
        store=OrderedFrameStore(table,source_generation=source_pin(g));frames=self.revision.revise(store,expected_new_source=store.source,expected_new_owner=store.owner)
        # Publication boundary: no result escapes if the source moved while
        # the new address store and frame generations were being prepared.
        if generation(encoder)!=g:raise ValueError('native source changed during frame revision')
        return MaintenanceResult(table,store,addresses,frames)

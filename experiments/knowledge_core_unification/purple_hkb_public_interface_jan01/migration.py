"""Explicit source-preserving codec/budget reissuance for the detached interface.

A hard-budget failure leaves observation authority committed and geometry
pending. Reconfigure storage deliberately without rewriting observation, source
revision, source root, or old runtime weights. All new pages revalidated; the
previous gate loses owner-map identity. This is not a native activation.
"""
from dataclasses import dataclass,field
from ..hkb.contract import require
from ..hkb.superposition import Memory
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..purple_hkb_complete_issuance_jan01.complete import _blocks
from ..purple_hkb_complete_issuance_jan01.strict import issue
from ..purple_hkb_delta_issuance_jan01.issuance import Gate
from ..purple_hkb_delta_issuance_jan01.directory import apply,descriptor,seal
from ..purple_hkb_delta_issuance_jan01.guard import ATLAS_MAPS
from .interface import BodyInterface

OWNER_ATTRS=('_active','_postings','_counts','_members','_anchors','_journal')

@dataclass(frozen=True)
class Plan:
    owner:str
    epoch:int
    source_directory:str
    generation:str|None
    codec:str
    width:int|None
    budget:int|None
    serial:int

@dataclass(frozen=True)
class MigrationReceipt:
    source_epoch:int
    source_directory:str
    previous_generation:str|None
    generation:str
    codec:str
    count:int
    pending_operations:tuple
    execution_permitted:bool=field(default=False,init=False)
    source_write:bool=field(default=False,init=False)

class Migrator:
    def __init__(self,body):
        require(type(body)is BodyInterface,'typed interface');self.body=body;self._serial=0;self._plan=None
    def prepare(self,codec,*,width=None,budget=None):
        b=self.body;b._source_ready();require(self._plan is None and b.gate.plan is None,'source or migration already prepared')
        require(codec in ('stock','hybrid','budget'),'explicit storage policy')
        if codec=='budget':require(width is None and type(budget)is int and 0<budget<=2**31,'explicit hard budget')
        else:require(type(width)is int and width in (256,512) and budget is None,'explicit width')
        epoch,generation,source=b._state();self._serial+=1
        self._plan=Plan(b._namespace(),epoch,source,generation,codec,width,budget,self._serial)
        return self._plan
    def cancel(self,plan):
        require(plan is self._plan and plan is not None,'foreign or missing migration');self._plan=None
    def commit(self,plan):
        require(plan is self._plan and plan is not None,'forged, canceled or stale migration')
        self._plan=None;b=self.body;b._source_ready();old=b.gate;o=b.owner;atlas=o._atlas
        require(old.plan is None and (b._namespace(),*b._state())==(plan.owner,plan.epoch,plan.generation,plan.source_directory),'stale source migration plan')
        m=old.issued.memory
        # No observation write or old page mutation. Full strict source check
        # before rewrapping the exclusive owner maps for new storage policy.
        if plan.codec=='stock':candidate=Memory.acquire(o,m.predicates,width=plan.width,seed=m.seed)
        elif plan.codec=='hybrid':candidate=HybridMemory.acquire(o,m.predicates,width=plan.width,seed=m.seed)
        else:candidate=BudgetMemory.acquire(o,m.predicates,budget=plan.budget,seed=m.seed,optimize='memory')
        full,_=issue(candidate,o)
        root,_=apply(None,{s.key:descriptor(s) for p in _blocks(candidate) for s in p.slots})
        require(seal(root)==plan.source_directory and full.epoch==plan.epoch and old.guard.current(),'source directory changed during storage migration')
        saved=tuple(getattr(o,k) for k in OWNER_ATTRS);amaps=tuple(getattr(atlas,k) for k in ATLAS_MAPS);old_history=atlas._history;source_epoch=atlas.epoch;raw_bytes=atlas._raw_bytes
        try:
            new=Gate(candidate,o,prior=full)
            require(new.issued.current() and not old.guard.current() and new.issued.epoch==source_epoch
                    and seal(new.issued.root)==plan.source_directory and atlas._history is old_history
                    and atlas._raw_bytes==raw_bytes and all(getattr(atlas,k)is v for k,v in zip(ATLAS_MAPS,amaps)),
                    'new authority not exactly reissued')
        except Exception:
            # Never restore over a concurrent source mutation. On a constructor
            # error with unchanged immutable Atlas refs, restore only wrappers.
            if (atlas.epoch==source_epoch and atlas._history is old_history and atlas._raw_bytes==raw_bytes
                and all(getattr(atlas,k)is v for k,v in zip(ATLAS_MAPS,amaps))):
                for key,val in zip(OWNER_ATTRS,saved):setattr(o,key,val)
            raise
        receipt=MigrationReceipt(source_epoch,plan.source_directory,plan.generation,candidate.generation,plan.codec,full.count,b._pending_operations)
        b.gate=new;b._pending_operations=()
        return receipt

"""Read-only external correlation crash-consistency/audit protocol.

No GOA ledger, no native/HKB writes, no callback that performs recovery or
consumption, no implication of rollback. External owner persists and serializes
all phases. This verifier checks provided durable metadata, not storage truth.
"""
from dataclasses import dataclass
from .goa_native import _sha
from .live_cut_guard import LIVE,FIXTURE
from .selected_acquisition_lane import _native_cut_pin,_check_native_cut_pin

MAX_STAGES=32

@dataclass(frozen=True,slots=True)
class DurableStage:
    seq:int # externally persisted monotonic sequence, never GOA-generated
    epoch:int # external owner generation/cut
    kind:str
    token:str
    reservation_sha:str
    capture_sha:str|None=None  # original actual chosen selected-lane proof
    commit_sha:str|None=None   # exact independent authoritative HKB commit receipt
    publication_sha:str|None=None
    recovery_sha:str|None=None  # explicit external confirmation, NOT rollback
    disposition:str=''         # declared quarantine/revoke/consume reason

@dataclass(frozen=True,slots=True,eq=False)
class DurableLedgerView:
    origin:str
    authority:object
    incarnation:object # real durable ledger incarnation, not event key
    owner:object
    bank:object
    clock:object
    world:object # exact currently observed HKB Map object
    current_epoch:int
    current_tick:int
    revision:int # external monotonic ledger revision
    token:str
    stages:tuple[DurableStage,...]

    def same(self,x):
        return type(x) is DurableLedgerView and all(getattr(self,k) is getattr(x,k) for k in ('authority','incarnation','owner','bank','clock','world')) and (self.origin,self.current_epoch,self.current_tick,self.revision,self.token,self.stages)==(x.origin,x.current_epoch,x.current_tick,x.revision,x.token,x.stages)

@dataclass(frozen=True,slots=True)
class DurableAudit:
    token:str
    stage:str
    ledger_revision:int
    missing:tuple[str,...]
    quarantine_required:bool
    original_native_acquisition_may_exist:bool
    authoritative_hkb_commit_may_exist:bool
    publication_current:bool
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False
    @property
    def rollback_permitted(self):return False
    @property
    def production_association_permitted(self):return False

class DurableSourceAudit:
    """One bounded read-only audit. No state survives beyond one invocation.
    The actual producer must guarantee linearizable durable read, fsync/transaction
    semantics, authenticated prefix, external replay policy, revocation and valid
    recovery/current proof. A fixture ledger cannot establish those guarantees.
    """
    def __init__(self,*,authority,incarnation,owner,bank,clock,read_ledger,authenticate_prefix,authenticate_recovery,authenticate_current,allow_fixture=False):
        if any(x is None for x in (authority,incarnation,owner,bank,clock)) or not all(callable(f) for f in (read_ledger,authenticate_prefix,authenticate_recovery,authenticate_current)) or type(allow_fixture) is not bool:
            raise ValueError('independent durable ledger authority required')
        self.authority=authority;self.incarnation=incarnation;self.owner=owner;self.bank=bank;self.clock=clock
        self.read=read_ledger;self.auth_prefix=authenticate_prefix;self.auth_recovery=authenticate_recovery;self.auth_current=authenticate_current;self.fixture=allow_fixture
    def audit(self,token,world):
        _sha(token)
        # Detached fixture may use an opaque bank object, but LIVE below must
        # supply actual stock bank. Record actual components before callbacks.
        native_pin=_native_cut_pin(self.owner,self.bank,allow_detached_bank=self.fixture)
        b=self.read(token)
        _check_native_cut_pin(self.owner,self.bank,native_pin,allow_detached_bank=self.fixture)
        if (type(b) is not DurableLedgerView or b.origin not in (LIVE,FIXTURE) or (b.origin==FIXTURE and not self.fixture) or
            b.authority is not self.authority or b.incarnation is not self.incarnation or b.owner is not self.owner or b.bank is not self.bank or
            b.clock is not self.clock or b.world is not world or b.token!=token):
            raise ValueError('foreign or detached durable correlation ledger')
        if b.origin==LIVE:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
            if type(world) is not Map or type(self.owner.chemistry) is not OrganismPhysiology or type(self.bank) is not NativeKnowledgeCore:
                raise ValueError('actual native/HKB current owner required')
        if (any(type(n) is not int or n<0 for n in (b.current_epoch,b.current_tick,b.revision)) or type(b.stages) is not tuple or
            not 1<=len(b.stages)<=MAX_STAGES or self.owner.chemistry.tick!=b.current_tick or self.owner.moe_cortex.global_clock_tick!=b.current_tick):
            raise ValueError('invalid current ledger/cut bounds')
        reservation=capture=commit=publication=None
        last_seq=-1;last_epoch=-1;state='empty';resume=None;quarantined=False;recovered=[]
        for i,s in enumerate(b.stages):
            if (type(s) is not DurableStage or s.token!=token or type(s.seq) is not int or type(s.epoch) is not int or
                not last_seq<s.seq<=b.revision or not last_epoch<s.epoch<=b.current_epoch):
                raise ValueError('duplicate, replayed or nonmonotone stage')
            last_seq,last_epoch=s.seq,s.epoch
            _sha(s.reservation_sha)
            for pin in (s.reservation_sha,s.capture_sha,s.commit_sha,s.publication_sha,s.recovery_sha):
                if pin is not None:_sha(pin)
            if s.kind=='reserve':
                if i!=0 or state!='empty' or any(x is not None for x in (s.capture_sha,s.commit_sha,s.publication_sha,s.recovery_sha)) or s.disposition:
                    raise ValueError('invalid initial durable reservation')
                reservation=s.reservation_sha;state='reserved'
                continue
            if s.reservation_sha!=reservation or state in ('empty','revoked','consumed'):
                raise ValueError('foreign reservation or terminal ledger replay')
            if s.kind=='capture':
                if state!='reserved' or capture is not None or not s.capture_sha or s.capture_sha==reservation or any(x is not None for x in (s.commit_sha,s.publication_sha,s.recovery_sha)) or s.disposition:
                    raise ValueError('capture out of order or duplicate')
                capture=s.capture_sha;state='captured'
            elif s.kind=='commit':
                if state!='captured' or s.capture_sha!=capture or not s.commit_sha or s.commit_sha in (reservation,capture) or commit is not None or s.publication_sha is not None or s.recovery_sha is not None or s.disposition:
                    raise ValueError('commit missing original capture or duplicate')
                commit=s.commit_sha;state='committed'
            elif s.kind=='publish':
                if state!='committed' or s.capture_sha!=capture or s.commit_sha!=commit or not s.publication_sha or s.publication_sha in (reservation,capture,commit) or publication is not None or s.recovery_sha is not None or s.disposition:
                    raise ValueError('publication lacks current original commit or duplicates')
                publication=s.publication_sha;state='published'
            elif s.kind=='quarantine':
                if state not in ('reserved','captured','committed','published') or (s.capture_sha,s.commit_sha,s.publication_sha)!=(capture,commit,publication) or s.recovery_sha is not None or not s.disposition:
                    raise ValueError('quarantine missing exact prefix')
                # A published receipt cannot simply be revived. A later
                # transaction must separately requalify and republish.
                resume=state if state!='published' else None;state='quarantined';quarantined=True
            elif s.kind=='recover':
                if state!='quarantined' or resume is None or (s.capture_sha,s.commit_sha,s.publication_sha)!=(capture,commit,publication) or not s.recovery_sha or s.recovery_sha in recovered or s.disposition!='externally_confirmed':
                    raise ValueError('recovery requires explicit original-prefix external confirmation')
                if self.auth_recovery(b,s,resume) is not True:raise ValueError('external recovery confirmation refused')
                recovered.append(s.recovery_sha);state=resume;resume=None;quarantined=False
            elif s.kind in ('consume','revoke'):
                if (s.kind=='consume' and state!='published') or (s.capture_sha,s.commit_sha,s.publication_sha)!=(capture,commit,publication) or s.recovery_sha is not None or not s.disposition:
                    raise ValueError('consumption/revocation missing current publication or prefix')
                state='consumed' if s.kind=='consume' else 'revoked';quarantined=True
            else:raise ValueError('unknown durable phase; no implicit rollback')
        if self.auth_prefix(b) is not True:
            raise ValueError('durable authenticated original prefix refused')
        if state=='published' and self.auth_current(b) is not True:
            raise ValueError('published correlation no longer current or externally spent')
        fresh=self.read(token)
        if not b.same(fresh) or self.owner.chemistry.tick!=b.current_tick or self.owner.moe_cortex.global_clock_tick!=b.current_tick:raise ValueError('durable ledger advanced or changed during audit')
        _check_native_cut_pin(self.owner,self.bank,native_pin,allow_detached_bank=self.fixture)
        # A ledger read can linearize before external consume/revocation and
        # return the prior snapshot. Reconfirm after the first final read.
        # This narrows the window, not a substitute for producer serialization.
        confirm=self.read(token)
        if not b.same(confirm):raise ValueError('durable ledger advanced after final read')
        _check_native_cut_pin(self.owner,self.bank,native_pin,allow_detached_bank=self.fixture)
        missing=tuple(x for x,pin in (('native_capture',capture),('authoritative_hkb_commit',commit),('association_publication',publication)) if pin is None)
        # Interruption is never proof an operation did not happen: external
        # producer must reconcile real stores under original token before a
        # recovery/initial action. In particular reserve-only may hide an
        # acquisition whose receipt was not persisted; commit receipt absent
        # may hide an already committed Map. Always explicitly reconcile.
        needs=quarantined or state in ('reserved','captured','committed')
        return DurableAudit(token,state,b.revision,missing,needs,state!='empty',state!='empty',state=='published')

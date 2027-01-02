"""Read-only acquisition refresh for existing HKB observation.
No fact creation, source producer, native scheduling or independence grant.
"""
from dataclasses import dataclass
from .goa_native import FactPin,_sha
from .live_cut_guard import LIVE,FIXTURE
from .selected_acquisition_lane import SelectedAcquisition,verify_selected_acquisition,_native_cut_pin,_check_native_cut_pin

@dataclass(frozen=True,slots=True,eq=False)
class RefreshReservation:
    origin:str
    authority:object
    clock:object
    owner:object
    bank:object
    before_world:object
    existing_fact:object
    before_version:str
    before_scope_version:str
    token:str
    intent:str # retain_existing or corroborating_row
    expected_row_key:str
    expected_group:str
    old_source_receipt:str
    old_event_key:str
    old_event_tick:int
    new_observation_receipt:str
    input_carrier:str
    epoch:int
    tick:int
    bank_revision:int
    bank_sha:str

@dataclass(frozen=True,slots=True,eq=False)
class RefreshCommit:
    reservation:RefreshReservation
    selected:SelectedAcquisition
    world:object
    fact:object
    map_version:str
    scope_version:str
    law_digest:str
    epoch:int
    native_tick:int
    current_source_receipt:str
    acquisition_token:str
    commit_token:str

@dataclass(frozen=True,slots=True,eq=False)
class RefreshResult:
    token:str
    existing_fact_id:str
    current_fact:FactPin
    existing_group:str
    current_group:str
    group_status:str
    externally_added_corroborating_row:bool
    actual_new_event_key:str
    observed_receipt:str
    epoch:int
    @property
    def new_independent_source_count(self):return 0
    @property
    def independent_evidence_qualified(self):return False
    @property
    def new_hkb_fact_written(self):return False
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False
    @property
    def production_association_permitted(self):return False

class SourceRefreshVerifier:
    """One bounded refresh: externally authenticate old association, original
    pre-issued correlation, new selected capture, and current exact HKB truth.
    Caller-owned ledger enforces cross-verifier replay, monotonic cut & revocation.
    Same content/version can be retained; new selected Event and receipt required.
    """
    def __init__(self,*,authority,clock,owner,bank,read_reservation,read_commit,
                 authenticate_existing,authenticate_reservation,authenticate_capture,
                 authenticate_commit,current_cut,allow_fixture=False):
        if authority is None or clock is None or owner is None or bank is None or type(allow_fixture) is not bool or not all(callable(f) for f in (read_reservation,read_commit,authenticate_existing,authenticate_reservation,authenticate_capture,authenticate_commit,current_cut)):
            raise ValueError('independent source refresh authority required')
        self.authority=authority;self.clock=clock;self.owner=owner;self.bank=bank
        self.read_reservation=read_reservation;self.read_commit=read_commit
        self.old_auth=authenticate_existing;self.res_auth=authenticate_reservation;self.capture_auth=authenticate_capture;self.commit_auth=authenticate_commit
        self.current_cut=current_cut;self.fixture=allow_fixture;self.used=False
    def verify(self,*,reservation,commit,expected_fact,world,page,event,law_digest):
        from ziwago.memory.native_knowledge_core import Event,Page,NativeKnowledgeCore
        if self.used:raise ValueError('refresh verifier already consumed')
        self.used=True
        r=reservation;c=commit
        if (type(r) is not RefreshReservation or type(c) is not RefreshCommit or type(c.selected) is not SelectedAcquisition or
            type(expected_fact) is not FactPin or type(page) is not Page or type(event) is not Event or type(self.bank) is not NativeKnowledgeCore or
            r.authority is not self.authority or r.clock is not self.clock or r.owner is not self.owner or r.bank is not self.bank or
            c.reservation is not r or r.origin not in (LIVE,FIXTURE) or c.selected.origin!=r.origin or (r.origin==FIXTURE and not self.fixture)):
            raise ValueError('foreign or detached refresh authority')
        if r.origin==LIVE:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            if type(r.before_world) is not Map or type(world) is not Map or type(self.owner.chemistry) is not OrganismPhysiology:
                raise ValueError('actual HKB and native owner required')
        for s in (r.before_version,r.before_scope_version,r.token,r.old_source_receipt,r.new_observation_receipt,
                   r.input_carrier,r.bank_sha,c.map_version,c.scope_version,c.law_digest,c.current_source_receipt):
            _sha(s)
        if not (type(r.old_event_key) is str and r.old_event_key and type(r.expected_row_key) is str and r.expected_row_key and type(r.expected_group) is str and r.expected_group):
            raise ValueError('explicit existing source/event and expected row/group required')
        if any(type(n) is not int or n<0 for n in (r.old_event_tick,r.epoch,r.tick,r.bank_revision,c.epoch,c.native_tick)):
            raise ValueError('invalid refresh order')
        native_pin=_native_cut_pin(self.owner,self.bank)
        cut=self.current_cut()
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        if (type(cut) is not tuple or len(cut)!=3 or cut[0] is not world or any(type(n) is not int or n<0 for n in cut[1:]) or self.owner.chemistry.tick!=cut[2] or self.owner.moe_cortex.global_clock_tick!=cut[2]):
            raise ValueError('current exact refresh cut required')
        epoch,tick=cut[1:]
        actual=c.selected
        if not (r.epoch<actual.epoch<c.epoch<=epoch and r.old_event_tick<=r.tick<event.tick<=c.native_tick<=tick and r.bank_revision==actual.precommit_revision):
            raise ValueError('refresh must reserve before actual new acquisition and external commit')
        if (event.key==r.old_event_key or c.current_source_receipt==r.old_source_receipt or r.new_observation_receipt==r.old_source_receipt or
            actual.observed_receipt==r.old_source_receipt or actual.precommit_bank_sha!=r.bank_sha or actual.input_source!=r.input_carrier or actual.event is not event or
            c.acquisition_token!=r.token or c.commit_token!=r.token):
            raise ValueError('old Event/receipt reuse or correlation mismatch')
        old=r.existing_fact
        if (r.before_world.records.get(old.key) is not old or old.origin!='observation' or
            r.before_world.version!=r.before_version or r.before_world.scope_versions.get(old.scope)!=r.before_scope_version or
            world.records.get(old.key) is not old or c.world is not world or world.version!=c.map_version or
            world.scope_versions.get(old.scope)!=c.scope_version or c.law_digest!=law_digest):
            raise ValueError('existing current observation retracted, replaced or stale')
        p=expected_fact;f=world.records.get(p.id);role=world.schema.get(p.predicate)
        if (f is None or f is not c.fact or f.origin!='observation' or role is None or
            (p.id,p.context,p.subject,p.predicate,p.object,p.source)!=(f.key,f.scope,f.subject,f.role,f.obj,f.source) or
            (f.scope,f.subject,f.role,f.obj)!=(old.scope,old.subject,old.role,old.obj) or
            (f.key,f.source)!=(r.expected_row_key,r.expected_group) or
            p.status!='observation' or p.polarity!=1 or p.functional!=role.functional or
            (world.entities.get(f.subject),world.entities.get(f.obj))!=(role.domain,role.target) or
            p.version!=c.map_version or p.scope_version!=c.scope_version):
            raise ValueError('refresh changed proposition, row, source or current pin')
        # Functional conflicting values cannot authorize otherwise-identical refresh.
        before_role=r.before_world.schema.get(old.role)
        if before_role is None or (before_role.name,before_role.domain,before_role.target,before_role.functional)!=(role.name,role.domain,role.target,role.functional):
            raise ValueError('refresh changed predeclared role schema')
        if role.functional and (any(z.obj!=old.obj for z in world.lookup(old.scope,old.subject,old.role)) or
                                any(z.obj!=old.obj for z in r.before_world.lookup(old.scope,old.subject,old.role))):
            raise ValueError('current functional observation conflicts')
        if r.intent=='retain_existing':
            if f is not old or f.key!=old.key or f.source!=old.source:
                raise ValueError('retain refresh cannot add or replace a row')
            added=False
        elif r.intent=='corroborating_row':
            if f.key==old.key or f.key in r.before_world.records or world is r.before_world or c.map_version==r.before_version:
                raise ValueError('corroborating row must be externally newly committed same proposition')
            added=True
        else:raise ValueError('unknown refresh intent')
        if (self.read_reservation(r.token) is not r or self.read_commit(r.token) is not c or self.old_auth(r,old) is not True or self.res_auth(r) is not True):
            raise ValueError('external existing source/refresh reservation refused')
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        verify_selected_acquisition(receipt=actual,owner=self.owner,bank=self.bank,page=page,event=event,
            authority=self.authority,clock=self.clock,current_epoch=epoch,current_tick=tick,
            authenticate_capture=lambda a,p,ep,t:self.capture_auth(r,a,p,r.token,ep,t),allow_fixture=r.origin==FIXTURE)
        if self.commit_auth(c,expected_fact,world,law_digest) is not True:
            raise ValueError('external current refresh/source authority refused')
        fresh=self.current_cut()
        if type(fresh) is not tuple or len(fresh)!=3 or fresh[0] is not world or fresh[1:]!=cut[1:] or self.read_reservation(r.token) is not r or self.read_commit(r.token) is not c:
            raise ValueError('external refresh cut/receipt moved')
        # Ledger callbacks may race a monotonic external cut advance after
        # returning a snapshot. Re-read cut after final ledger reads. The
        # producer must still hold its serialized/paused cut until return.
        final_cut=self.current_cut()
        if type(final_cut) is not tuple or len(final_cut)!=3 or final_cut[0] is not world or final_cut[1:]!=cut[1:]:
            raise ValueError('external refresh cut changed after final ledger read')
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        group_status='same_group_refresh' if old.source==f.source else 'distinct_external_group_unqualified'
        return RefreshResult(r.token,old.key,p,old.source,f.source,group_status,added,event.key,actual.observed_receipt,epoch)

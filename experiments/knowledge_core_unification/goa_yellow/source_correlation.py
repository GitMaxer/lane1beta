"""Read-only external transaction correlation verifier, NOT a source producer."""
from dataclasses import dataclass
from .goa_native import _sha,FactPin
from .live_cut_guard import LIVE,FIXTURE
from .selected_acquisition_lane import SelectedAcquisition,verify_selected_acquisition,_native_cut_pin,_check_native_cut_pin

@dataclass(frozen=True,slots=True,eq=False)
class SourceReservation:
    origin:str
    authority:object
    clock:object
    native_owner:object
    bank:object
    before_world:object
    before_version:str
    before_scope_version:str|None
    token:str
    observation_receipt:str # independently observed source packet, not h or literal hash inference
    expected_fact:tuple[str,str,str,str,str,str]  # key/scope/subject/role/object/group
    input_carrier:str # planned actual input stamp, separate from source identity
    epoch:int # external monotonically serialized transaction epoch
    tick:int
    bank_revision:int
    bank_sha:str

@dataclass(frozen=True,slots=True,eq=False)
class SourceCommit:
    reservation:SourceReservation
    selected:SelectedAcquisition
    world:object
    fact:object # exact externally committed current Fact from world.records
    map_version:str
    scope_version:str
    law_digest:str
    epoch:int # external commit epoch after actual acquisition
    native_tick:int
    source_receipt:str # final independent current HKB/source correlation receipt
    acquisition_token:str # external capture stamps same pre-issued token
    commit_token:str # external commit ledger references same token

@dataclass(frozen=True,slots=True,eq=False)
class SourceCorrelation:
    token:str
    fact:FactPin
    observed_receipt:str
    event_key:str
    epoch:int
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False
    @property
    def production_association_permitted(self):return False

class SourceCorrelationVerifier:
    """One bounded correlation verifier, externally serialized cuts required.
    Exact current reservation and commit ledger identities plus callbacks
    attest original ordering/provenance and independent committed HKB source.
    authenticate_capture(reservation,selected,page,token,epoch,tick) must
    attest pre-issued token in the actual capture, not a late commit annotation.
    Local verifier is single-use; cross-verifier replay policy belongs to owner.
    No token issuance, acquisition, Map.revise, source writes or execution.
    """
    def __init__(self,*,authority,clock,owner,bank,read_reservation,read_commit,
                 authenticate_reservation,authenticate_capture,authenticate_commit,
                 current_cut,allow_fixture=False):
        if authority is None or clock is None or owner is None or bank is None or type(allow_fixture) is not bool or not all(callable(f) for f in (read_reservation,read_commit,authenticate_reservation,authenticate_capture,authenticate_commit,current_cut)):
            raise ValueError('independent source reservation/commit authority required')
        self.authority=authority;self.clock=clock;self.owner=owner;self.bank=bank;self.read_reservation=read_reservation;self.read_commit=read_commit
        self.auth_res=authenticate_reservation;self.auth_capture=authenticate_capture;self.auth_commit=authenticate_commit;self.current_cut=current_cut
        self.fixture=allow_fixture;self.used=False
    def verify(self,*,reservation,commit,expected_fact,world,page,event,law_digest):
        if self.used:raise ValueError('correlation verifier already consumed')
        self.used=True # even refusals consume local capability
        from ziwago.memory.native_knowledge_core import Event,Page,NativeKnowledgeCore
        r=reservation;c=commit
        if (type(r) is not SourceReservation or type(c) is not SourceCommit or type(expected_fact) is not FactPin or
            type(c.selected) is not SelectedAcquisition or type(event) is not Event or type(page) is not Page or type(self.bank) is not NativeKnowledgeCore or c.reservation is not r or r.authority is not self.authority or
            r.clock is not self.clock or r.native_owner is not self.owner or r.bank is not self.bank or
            r.origin not in (LIVE,FIXTURE) or (r.origin==FIXTURE and not self.fixture) or c.selected.origin!=r.origin):
            raise ValueError('foreign or detached external correlation')
        if r.origin==LIVE:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            if type(world) is not Map or type(r.before_world) is not Map or type(self.owner.chemistry) is not OrganismPhysiology:
                raise ValueError('actual HKB/native owner types required')
        for s in (r.before_version,r.token,r.observation_receipt,r.input_carrier,r.bank_sha,c.map_version,c.scope_version,c.law_digest,c.source_receipt):
            _sha(s)
        if r.before_scope_version is not None:_sha(r.before_scope_version)
        if type(r.expected_fact) is not tuple or len(r.expected_fact)!=6 or not all(type(v) is str and v for v in r.expected_fact):
            raise ValueError('predeclared directed fact/group required')
        for n in (r.epoch,r.tick,r.bank_revision,c.epoch,c.native_tick):
            if type(n) is not int or n<0:raise ValueError('invalid ordering')
        native_pin=_native_cut_pin(self.owner,self.bank)
        cut=self.current_cut()
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        if (type(cut) is not tuple or len(cut)!=3 or cut[0] is not world or
            any(type(n) is not int or n<0 for n in cut[1:]) or self.owner.chemistry.tick!=cut[2] or self.owner.moe_cortex.global_clock_tick!=cut[2]):
            raise ValueError('current exact owner/Map cut required')
        epoch,tick=cut[1:]
        actual=c.selected
        if not (r.epoch<actual.epoch<c.epoch<=epoch and r.tick<event.tick<=c.native_tick<=tick and r.bank_revision==actual.precommit_revision):
            raise ValueError('reservation/acquisition/commit ordering invalid')
        if (actual.precommit_bank_sha!=r.bank_sha or actual.input_source!=r.input_carrier or actual.event is not event or
            c.acquisition_token!=r.token or c.commit_token!=r.token):
            raise ValueError('original input/correlation stamp mismatch')
        if (r.before_world.version!=r.before_version or r.before_world.scope_versions.get(r.expected_fact[1])!=r.before_scope_version or
            c.world is not world or world is r.before_world or c.map_version!=world.version or c.map_version==r.before_version or
            c.scope_version!=world.scope_versions.get(r.expected_fact[1]) or c.law_digest!=law_digest):
            raise ValueError('independent current HKB commit/generation/law mismatch')
        p=expected_fact
        target=(p.id,p.context,p.subject,p.predicate,p.object,p.source)
        f=world.records.get(p.id);role=world.schema.get(p.predicate)
        if (target!=r.expected_fact or f is None or c.fact is not f or role is None or
            (f.key,f.scope,f.subject,f.role,f.obj,f.source)!=target or f.origin!='observation' or
            p.status!='observation' or p.polarity!=1 or p.functional!=role.functional or
            (world.entities.get(p.subject),world.entities.get(p.object))!=(role.domain,role.target) or
            p.version!=c.map_version or p.scope_version!=c.scope_version):
            raise ValueError('exact externally committed current observed Fact mismatch')
        prior=r.before_world.records.get(p.id)
        if prior is not None and (prior.key,prior.scope,prior.subject,prior.role,prior.obj,prior.source)==target:
            raise ValueError('pre-existing identical Fact does not establish a new attributable observation')
        if self.read_reservation(r.token) is not r or self.read_commit(r.token) is not c or self.auth_res(r) is not True:
            raise ValueError('external reservation or commit ledger authority refused')
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        verify_selected_acquisition(receipt=actual,owner=self.owner,bank=self.bank,page=page,event=event,
            authority=self.authority,clock=self.clock,current_epoch=epoch,current_tick=tick,
            authenticate_capture=lambda a,p,ep,t:self.auth_capture(r,a,p,c.acquisition_token,ep,t),allow_fixture=r.origin==FIXTURE)
        if self.auth_commit(c,expected_fact,world,law_digest) is not True:
            raise ValueError('independent HKB observation/commit authority refused')
        new=self.current_cut()
        if type(new) is not tuple or len(new)!=3 or new[0] is not world or new[1:]!=cut[1:] or self.read_reservation(r.token) is not r or self.read_commit(r.token) is not c:
            raise ValueError('external correlation changed during verification')
        # Ledger callbacks may race a monotonic external cut advance after
        # returning a snapshot. Re-read cut after final ledger reads. The
        # producer must still hold its serialized/paused cut until return.
        final_cut=self.current_cut()
        if type(final_cut) is not tuple or len(final_cut)!=3 or final_cut[0] is not world or final_cut[1:]!=cut[1:]:
            raise ValueError('external correlation cut changed after final ledger read')
        _check_native_cut_pin(self.owner,self.bank,native_pin)
        return SourceCorrelation(r.token,p,actual.observed_receipt,event.key,epoch)

"""Detached producer receipt validation, never infer acquisition attribution from Event label.
An independent serialized producer must supply original precommit observation and
authenticate its current association. This helper never selects or rewrites Events.
"""
from dataclasses import dataclass
from .goa_native import _sha,bounded_native_capacity
from .live_cut_guard import LIVE,FIXTURE

@dataclass(frozen=True,slots=True)
class SelectedLane:
    tick:int
    zone:int
    record:str
    kind:str
    tile:int
    geometry:str
    base:str
    afferent:str
    dose:float
    # Fallback source has no pre-existing Page identity.
    old_page:tuple|None  # key, revision, fingerprint, Event key, carrier hash

@dataclass(frozen=True,slots=True)
class SelectedAcquisition:
    origin:str
    authority:object
    clock:object
    owner:object
    bank:object
    epoch:int # original monotonic acquisition epoch, not current output epoch
    precommit_revision:int
    precommit_bank_sha:str
    reserved_source_name_absent:bool # original precommit bank, attested by producer
    input_source:str
    event:object # exact originally selected physical Event
    lane:SelectedLane
    frame_hashes:tuple[str,str,str]  # original spikes/Mesh/final-source tensors
    counts:tuple[int,int]
    frame_energy:float
    page_key:str
    page_revision:int
    page_sha:str
    page_event:str
    observed_receipt:str

@dataclass(frozen=True,slots=True)
class AcquisitionLaneVerdict:
    observed_receipt:str
    event_key:str
    selected_lane_record:str
    @property
    def execution_permitted(self):return False
    @property
    def production_association_permitted(self):return False

def _native_cut_pin(owner,bank,*,allow_detached_bank=False):
    """Snapshot cheap supported stock owner attributes, no full inventory.
    External callbacks must not race current native revision/incarnation/clock."""
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
    if type(bank) is NativeKnowledgeCore:
        capacity=bounded_native_capacity(bank);revision=bank.revision
        if type(revision) is not int or revision<0:raise ValueError('invalid native bank revision')
    elif allow_detached_bank:capacity=revision=None
    else:raise ValueError('exact stock bank required')
    try:
        chem=owner.chemistry;cortex=owner.moe_cortex
        tick=chem.tick;cortex_tick=cortex.global_clock_tick
    except AttributeError as ex:raise ValueError('exact native clock components required') from ex
    if type(tick) is not int or type(cortex_tick) is not int or tick<0 or tick!=cortex_tick:
        raise ValueError('native owner clocks disagree')
    return (chem,cortex,tick,revision,capacity)

def _check_native_cut_pin(owner,bank,pin,*,allow_detached_bank=False):
    fresh=_native_cut_pin(owner,bank,allow_detached_bank=allow_detached_bank)
    if fresh[0] is not pin[0] or fresh[1] is not pin[1] or fresh[2:]!=pin[2:]:
        raise ValueError('native owner clock/capacity/revision changed during external source callback')

def verify_selected_acquisition(*, receipt, owner, bank, page, event, authority, clock,
                                current_epoch, current_tick, authenticate_capture,
                                allow_fixture=False):
    """External callback authenticates original precommit lane/frame/owner AND
    current monotonic cut. Content hashes alone cannot provide occurrence.
    No alternative candidate substitution; verify actual committed Event only."""
    from ziwago.memory.native_knowledge_core import Event,Page,NativeKnowledgeCore
    if (type(receipt) is not SelectedAcquisition or type(receipt.lane) is not SelectedLane or
        type(bank) is not NativeKnowledgeCore or type(page) is not Page or type(event) is not Event or
        receipt.owner is not owner or receipt.bank is not bank or receipt.authority is not authority or receipt.clock is not clock or
        type(current_epoch) is not int or type(current_tick) is not int or not callable(authenticate_capture) or
        receipt.origin not in (LIVE,FIXTURE) or (receipt.origin==FIXTURE and not allow_fixture)):
        raise ValueError('independent selected acquisition authority required')
    native_pin=_native_cut_pin(owner,bank)
    if any(type(n) is not int or n<0 for n in (receipt.epoch,receipt.precommit_revision,receipt.page_revision,receipt.lane.tick,receipt.lane.zone,receipt.lane.tile)) or not receipt.epoch<=current_epoch or not receipt.precommit_revision<bank.revision:
        raise ValueError('acquisition cut/revision invalid')
    if owner.chemistry.tick!=current_tick or owner.moe_cortex.global_clock_tick!=current_tick:
        raise ValueError('current physical clock invalid')
    if not any(p is page for p in bank.pages):raise ValueError('current Page required')
    if type(receipt.event) is not Event or receipt.event is not event or event.tick>current_tick:
        raise ValueError('original exact selected Event required')
    if (receipt.input_source!=event.source or event.source!=page.code.fingerprint or
        (receipt.page_key,receipt.page_revision,receipt.page_sha,receipt.page_event)!=(page.key,page.revision,page.fingerprint,page.event) or
        (receipt.lane.tick,receipt.lane.zone)!=(event.tick,event.zone) or page.event!=event.key or page.zone!=event.zone or
        event.read_record not in ('source','observed_source',event.source) or
        not event.local_delivery or event.spikes<=0 or event.mesh_tags<=0 or event.energy<bank.min_energy or
        receipt.counts!=(event.spikes,event.mesh_tags) or receipt.frame_energy!=event.energy):
        raise ValueError('actual committed Event/Page/lane/frame mismatch')
    if type(receipt.frame_hashes) is not tuple or len(receipt.frame_hashes)!=3 or not receipt.lane.kind:
        raise ValueError('original physical frame/lane required')
    for s in (receipt.precommit_bank_sha,receipt.input_source,receipt.observed_receipt,receipt.page_sha,receipt.lane.geometry,receipt.lane.base,receipt.lane.afferent,*receipt.frame_hashes):_sha(s)
    # Explicitly require actual source-fallback lane, not existing Page even if
    # alleged carrier equal, read_record observed_source, or reserved name.
    if receipt.lane.record!='source' or receipt.lane.old_page is not None or receipt.reserved_source_name_absent is not True:
        raise ValueError('selected acquisition observed an existing Page, not requested input lane')
    if receipt.lane.dose!=0.0 or receipt.lane.base!=receipt.lane.afferent:
        raise ValueError('observe-only physical input receipt required')
    if authenticate_capture(receipt,page,current_epoch,current_tick) is not True:
        raise ValueError('external original physical capture/current source association refused')
    _check_native_cut_pin(owner,bank,native_pin)
    return AcquisitionLaneVerdict(receipt.observed_receipt,event.key,receipt.lane.record)

def selected_lane_authenticator(*,read_capture,owner,bank,authority,clock,current_cut,authenticate_capture,allow_fixture=False):
    """Stricter callback for existing verify_observed_source/recursive guard.
    Original capture and current cut supplied by trusted independent producer;
    observed receipt pin must match claim. No automatic associations."""
    def authenticate(claim,page):
        native_pin=_native_cut_pin(owner,bank)
        r=read_capture(claim,page);epoch,tick=current_cut()
        _check_native_cut_pin(owner,bank,native_pin)
        if type(r) is not SelectedAcquisition or r.observed_receipt!=claim.observed_event_receipt:return False
        verify_selected_acquisition(receipt=r,owner=owner,bank=bank,page=page,event=claim.event,
                                    authority=authority,clock=clock,current_epoch=epoch,current_tick=tick,
                                    authenticate_capture=authenticate_capture,allow_fixture=allow_fixture)
        if current_cut()!=(epoch,tick):raise ValueError('producer cut moved while validating selected acquisition')
        _check_native_cut_pin(owner,bank,native_pin)
        return True
    return authenticate


def require_selected_lane_authority(batch, authenticate_capture):
    """Gate before any generic Event/source callback or native association.
    Live admission cannot reuse a fixture receipt even if all metadata matches.
    Fixture compatibility is retained only with explicit FIXTURE origin."""
    if batch.origin==LIVE and not callable(authenticate_capture):
        raise ValueError('live association requires independent selected acquisition lane authority')
    for row in batch.rows:
        r=getattr(row,'selected_acquisition',None)
        if r is None:
            if batch.origin==LIVE:
                raise ValueError('live association requires selected acquisition lane receipt for every leaf')
            continue
        if type(r) is not SelectedAcquisition or r.origin!=batch.origin or not callable(authenticate_capture):
            raise ValueError('selected acquisition lane receipt origin/authority mismatch')


def verify_association_selected_lane(batch,row,page,event,observed_receipt,authenticate_capture):
    """Called per distinct leaf by BOTH external association contracts.
    Separate HKB mapping authentication still required. Never implicitly trust
    an Event callback, caller-claimed lane, or fixture origin in live mode."""
    r=row.selected_acquisition
    if r is None:
        if batch.origin==LIVE:raise ValueError('live association missing selected acquisition receipt')
        return
    if type(r) is not SelectedAcquisition or r.origin!=batch.origin or r.observed_receipt!=observed_receipt:
        raise ValueError('selected acquisition lane/source receipt mismatch')
    verify_selected_acquisition(receipt=r,owner=batch.owner,bank=batch.bank,page=page,event=event,
        authority=batch.authority,clock=batch.clock,current_epoch=batch.epoch,current_tick=batch.tick,
        authenticate_capture=authenticate_capture,allow_fixture=batch.origin==FIXTURE)

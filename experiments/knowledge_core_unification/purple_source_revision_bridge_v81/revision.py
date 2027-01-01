"""Prospective explicit revoke -> independently enroll -> pending append.

Actual P58/P64 Registry/PilotScope/Bank, P63 role arithmetic in a disposable
fixture. The coordinator NEVER creates/revokes external Registry entries. No
same-scope overwrite, fact truth, decoder permission or live Flat integration.
"""
from dataclasses import dataclass
import torch
import hashlib

from registration import Session,Packet,FIELDS,row_sha,tsha,req
from pilot_scope import LiteralOccurrence,capture_bank
from pending import Registrar
from lifecycle import RoleFrame,ROLES,frame_ids,digest,jam

@dataclass(frozen=True,eq=False)
class VersionGrant:
    source_id:str
    old_scope:str
    old_revision:int
    old_witness:str
    new_scope:str
    new_revision:int
    new_occurrence:str
    new_raw_sha:str
    registry_epoch:int
    old_frame_pin:str
    new_frame_sha:str

@dataclass(frozen=True,eq=False)
class RevisionToken:
    generation:int

@dataclass(frozen=True)
class HistoricalView:
    source_id:str
    revision:int
    occurrence_id:str
    row:int
    row_sha:str
    physical_row_bytes:tuple[bytes,...]
    role_snapshot:bytes
    role_pin:str
    execution_permitted:bool=False

class RevisionBridge:
    """One explicit externally declared version change under a fixed fixture.

    Registry authority is external and irreversible from this bridge. Sealing
    actual revocation and observing later independent enrollment are distinct
    steps; neither can be made atomic by the native Registry API.
    """
    def __init__(self,session,frame,old_packet,expected_new_receipt,new_frame,role):
        req(type(session)is Session and type(frame)is RoleFrame and type(old_packet)is Packet and type(expected_new_receipt)is LiteralOccurrence,'exact coupled component types')
        self.session=session;self._owner=session.owner;self._scope=session.scope;self._lineage=self._scope._lease
        self._active=old_packet;self._frame=frame;self._old=old_packet;self._expected=expected_new_receipt;self._role=role
        self._encoder=frame.encoder;self._kernel=frame.kernel;self._mode=frame.mode
        self._generation=0;self._status='ACTIVE_OLD';self._reg=Registrar(session);self._pending=None;self._new_packet=None;self._consumed=False
        self._epoch=session.registry.epoch;self._revoked_epoch=None
        self._spans=frame_ids(new_frame,session.encoder.vocab_size)
        self._check_owner(self._owner)
        self.session._validate(self._owner,old_packet)
        a,b=old_packet.receipt,expected_new_receipt
        req(role in ROLES and a.role==b.role==role and a.source_class==b.source_class=='p74-recipient-span','same literal role/source class')
        req(a.source_id==b.source_id and b.revision==a.revision+1 and a.scope!=b.scope and a.occurrence_id!=b.occurrence_id,'external logical source version and distinct event scope')
        req(b.occurrence_id not in session.registry._occ and not session.registry.current(b),'new version must be independently enrolled later')
        req(frame.encoder is session.encoder and frame._state.source==old_packet.full_ids and frame._state.spans[ROLES.index(role)]==old_packet.selected_ids,'old role source/span')
        req([i for i in range(len(ROLES))if self._spans[i]!=frame._state.spans[i]]==[ROLES.index(role)],'exact one role revision')
        entry=session._entries.get(old_packet.scope_key)
        req(entry is not None and entry.packet.witness==old_packet.witness and entry.row_sha==row_sha(self._owner,entry.row),'old committed row/occurrence')
        snap=frame.snapshot();self._history=HistoricalView(a.source_id,a.revision,a.occurrence_id,entry.row,entry.row_sha,
                            tuple(getattr(self._owner,k)[entry.row].detach().numpy().tobytes()for k in FIELDS[:3]),snap,snap[-32:].hex())
        self._historical_ticket=frame.restore_ticket_fixture()
        self._old_bank_digest=self._owner.digest()
        self._old_ledger=tuple(session._entries.items())
        self._old_rows=session.rows
        self._grant=VersionGrant(a.source_id,a.scope,a.revision,old_packet.witness,b.scope,b.revision,b.occurrence_id,b.raw_sha,self._epoch,
                                  self._history.role_pin,digest(jam(self._spans)))
    @property
    def generation(self):return self._generation
    @property
    def status(self):return self._status
    def _check_owner(self,owner):
        self._scope.check(owner)
        req(owner is self._owner and self.session.scope is self._scope and self._scope._lease is self._lineage,'same actual Bank/PilotScope')
    def _check_grant(self,g):
        req(type(g)is VersionGrant and g is self._grant and not self._consumed,'exact unused declared version grant')
        a,b=self._old.receipt,self._expected
        req((g.source_id,g.old_scope,g.old_revision,g.old_witness,g.new_scope,g.new_revision,g.new_occurrence,g.new_raw_sha,g.registry_epoch,g.old_frame_pin,g.new_frame_sha)==
            (a.source_id,a.scope,a.revision,self._old.witness,b.scope,b.revision,b.occurrence_id,b.raw_sha,self._epoch,self._history.role_pin,digest(jam(self._spans))),'exact declared grant content')
    def grant_fixture(self):
        req(not self._consumed,'version grant consumed')
        return self._grant
    def _historic_bytes_exact(self):
        h=self._history
        return h.execution_permitted is False and h.role_snapshot[-32:].hex()==h.role_pin and hashlib.sha256(h.role_snapshot[:-32]).hexdigest()==h.role_pin and h.row_sha==row_sha(self._owner,h.row) and all(getattr(self._owner,k)[h.row].detach().numpy().tobytes()==v for k,v in zip(FIELDS[:3],h.physical_row_bytes))
    def history_view(self):
        """Raw historical artifact bytes, no current source/score/row authority."""
        req(self._historic_bytes_exact(),'historical row bytes changed')
        return self._history
    def payload(self):
        # Excludes external Registry epoch and bridge monotonic state when comparing
        # physical side-effects of revocation, includes active role pointer.
        return (self.session.snapshot()[:-1],None if self._frame is None else self._frame.snapshot(),None if self._active is None else self._active.witness,self._history)
    def _old_only(self):
        req(self._owner.digest()==self._old_bank_digest and self.session.rows is self._old_rows
            and tuple(self.session._entries.items())==self._old_ledger and self._historic_bytes_exact(),'old historical Bank/ledger not exact')
    def seal_revocation(self,owner,grant):
        self._check_owner(owner);self._check_grant(grant)
        req(self._status=='ACTIVE_OLD' and self.session.registry.epoch==self._epoch+1,'observe sole external revocation first')
        r=self.session.registry;a=self._old.receipt
        req(r._occ.get(a.occurrence_id)is a and a.occurrence_id in r._revoked and not r.current(a),'actual old occurrence externally revoked')
        req(self._expected.occurrence_id not in r._occ,'new enrollment must follow revocation witness')
        self._old_only();req(self._frame.snapshot()==self._history.role_snapshot,'historical frame before revocation')
        # Detach the old role frame from active view; immutable historical bytes retained.
        self._active=None;self._frame=None;self._status='REVOKED_NO_ACTIVE_VERSION';self._generation+=1;self._revoked_epoch=r.epoch
    def bind_enrolled(self,owner,grant):
        self._check_owner(owner);self._check_grant(grant)
        req(self._status=='REVOKED_NO_ACTIVE_VERSION' and self._new_packet is None and self.session.registry.epoch==self._revoked_epoch+1,'observe exactly one subsequent independent enrollment')
        r=self.session.registry;a=self._old.receipt;b=self._expected
        req(a.occurrence_id in r._revoked and not r.current(a) and r._occ.get(b.occurrence_id)is b and r.current(b),'exact independently enrolled new version and revoked old')
        p=self.session.packet(b);self.session._validate(owner,p)
        req(p.selected_ids==self._spans[ROLES.index(self._role)],'new literal span matches declared edited role frame')
        self._old_only()
        self._new_packet=p;self._status='REVISION_ENROLLED_NOT_COMMITTED'
        return p
    def _check_new(self,p):
        req(p is self._new_packet and p.receipt is self._expected and self.session.registry.epoch==self._revoked_epoch+1,'current exact issued version packet')
        self.session._validate(self._owner,p)
        req(self._old.receipt.occurrence_id in self.session.registry._revoked and not self.session.registry.current(self._old.receipt),'old version no longer revoked')
        req(p.selected_ids==self._spans[ROLES.index(self._role)] and p.receipt.revision==self._old.receipt.revision+1,'exact new observed role span and revision')
    def stage(self,owner,grant,packet,frame,encoder,kernel,mode,*,inject=None):
        self._check_owner(owner);self._check_grant(grant)
        req(self._status=='REVISION_ENROLLED_NOT_COMMITTED' and self._pending is None,'one pending version')
        self._check_new(packet);self._old_only()
        req(encoder is self.session.encoder and encoder is self._encoder and kernel is self._kernel and mode==self._mode and frame_ids(frame,encoder.vocab_size)==self._spans and digest(jam(self._spans))==grant.new_frame_sha,'exact predeclared frame')
        before=self.payload();pnd=self._reg.begin(owner,packet)
        try:
            if inject=='after_bank_stage':raise ValueError('injected revision stage failure')
            req(pnd.stage.execution_permitted is False,'no staged execution')
            # Historical frame is restored ONLY as a private mechanical template,
            # never set as active source/role authority.
            proposed=RoleFrame.restore(encoder,kernel,mode,self._history.role_snapshot,self._historical_ticket)
            req(proposed._state.source==self._old.full_ids and proposed._state.spans[ROLES.index(self._role)]==self._old.selected_ids,'historical source/span pin')
            changed=proposed.edit(proposed.edit_ticket_fixture(self._role,packet.full_ids,frame),packet.full_ids,frame)
            req(proposed._state.source==packet.full_ids and proposed._state.spans==self._spans,'new private role edit')
            req(self.payload()==before and self._active is None and self._frame is None,'private stage leaked active version')
        except BaseException:
            self._reg.cancel(owner,pnd);self._status='BLOCKED_NO_ACTIVE_VERSION';self._consumed=True
            req(self.payload()==before,'failed stage altered historical payload');raise
        t=RevisionToken(self._generation)
        self._pending=(t,pnd,proposed,proposed.snapshot(),changed,before)
        self._status='PENDING_NEW_VERSION'
        return t
    def _pending_check(self,owner,grant,token):
        self._check_owner(owner);self._check_grant(grant)
        req(self._status=='PENDING_NEW_VERSION' and self._pending is not None and token is self._pending[0] and token.generation==self._generation,'current exact revision ticket')
        _,pnd,proposed,pin,changed,before=self._pending
        self._check_new(pnd.packet);self._reg._check(owner,pnd);self._old_only()
        req(self.payload()==before and proposed.snapshot()==pin and proposed._state.source==pnd.packet.full_ids and proposed._state.spans==self._spans,'exact staged version pin')
        return pnd,proposed,changed,before
    def commit(self,owner,grant,token,*,authorize_fixture=False,inject=None):
        pnd,proposed,changed,before=self._pending_check(owner,grant,token)
        req(authorize_fixture is True,'explicit disposable version commit')
        old_fields={k:getattr(owner,k)for k in FIELDS}
        rows=self.session.rows;entries=self.session._entries;epoch=self.session.registry.epoch
        generation=self._generation;self._consumed=True
        try:
            e=self._reg.commit(owner,pnd,authorize=True,inject_failure=inject=='after_bank_fields')
            if inject=='after_bank_commit':raise ValueError('injected after revision bank commit')
            self._frame=proposed;self._active=pnd.packet
            if inject=='after_frame_commit':raise ValueError('injected after revision frame commit')
            req(self._historic_bytes_exact() and e.row==len(rows) and e.packet is self._active and e.vector_sha==tsha(self.session.anchor(self._active)),'historical raw row/new physical source anchor')
            req(self.session.registry.epoch==epoch and self.session.registry.current(self._active.receipt) and not self.session.registry.current(self._old.receipt),'current new/revoked old')
        except BaseException:
            # Local computational rollback only. Never undo external revocation/enrollment.
            for k,v in old_fields.items():setattr(owner,k,v)
            self.session.rows=rows;self.session._entries=entries
            self._frame=None;self._active=None;self._pending=None;self._reg.discard_stale();self._status='BLOCKED_NO_ACTIVE_VERSION'
            req(self.payload()==before and self._generation==generation and self.session.registry.epoch==epoch and not self.session.registry.current(self._old.receipt),'revision failed commit local rollback')
            raise
        self._pending=None;self._generation+=1;self._status='ACTIVE_NEW'
        return e,changed
    def discard(self,owner,token):
        self._check_owner(owner)
        req(self._pending is not None and token is self._pending[0],'exact pending version cancellation')
        # May have been revoked externally since stage. Drop only the private stage.
        self._reg.discard_stale();self._pending=None;self._consumed=True;self._status='BLOCKED_NO_ACTIVE_VERSION'
        req(self._active is None and self._frame is None and self._historic_bytes_exact(),'discard changed history')
    def read_frame(self,owner,generation,packet,role):
        self._check_owner(owner)
        req(self._active is not None and self._frame is not None and self._status in ('ACTIVE_OLD','ACTIVE_NEW') and packet is self._active and type(generation)is int and generation==self._generation,'no current version frame')
        self.session._validate(owner,packet)
        req(self._frame._state.source==packet.full_ids and self._frame._state.spans[ROLES.index(self._role)]==packet.selected_ids and self._frame.encoder is self._encoder and self._frame.kernel is self._kernel and self._frame.mode==self._mode,'active frame/source drift')
        return {'observed':self._frame.read(self._frame.owner,self._frame.epoch,role),'execution_permitted':False}
    def read_bank(self,owner,generation,packet):
        self._check_owner(owner)
        req(self._active is not None and packet is self._active and type(generation)is int and generation==self._generation,'no current version Bank')
        self.session._validate(owner,packet)
        return {'observed':self.session.scoped_read(owner,packet,full_sdr=True),'execution_permitted':False}
    def restore_historical_active(self,owner,*_):
        self._check_owner(owner)
        # Deliberately no rollback of external authority or reactivation of old frame.
        raise ValueError('historical bytes are non-executable; no active source restore')

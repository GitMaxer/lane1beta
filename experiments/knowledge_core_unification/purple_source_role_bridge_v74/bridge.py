"""Disposable P58/P64 Bank + P63 role-frame bridge.

Exact fixture scope and occurrence binding; not authentication/authority for Flat,
source facts, decoder, teacher, execution or production. Single-threaded PilotScope.
"""
from dataclasses import dataclass
import hashlib,json
from types import MappingProxyType
import torch

from registration import Session,Packet,FIELDS,row_sha,tsha,req
from pilot_scope import capture_bank
from pending import Registrar
from lifecycle import RoleFrame,ROLES,frame_ids,sha_token_ids,digest,jam

@dataclass(frozen=True,eq=False)
class Permit:
    generation:int
    role:str
    old_witness:str
    new_witness:str
    registry_epoch:int
    old_role_pin:str
    new_frame_sha:str

@dataclass(frozen=True,eq=False)
class PendingToken:
    generation:int

@dataclass(frozen=True,eq=False)
class RestoreToken:
    generation:int

@dataclass(frozen=True)
class Snapshot:
    bank:object
    rows:tuple
    entries:tuple
    frame:bytes
    frame_ticket:object
    packet:Packet
    session_snapshot:tuple
    lineage:object
    registry_epoch:int

class Bridge:
    """One exact enrolled edit from old -> distinct new fixture event.
    The internal permit is issued only from the fixed enrolled pair, not from
    scores, target tokens, a copied packet or self-rehashed role ticket.
    """
    def __init__(self,session,frame,old_packet,new_packet,new_frame,role):
        req(type(session)is Session and type(frame)is RoleFrame and type(old_packet)is Packet and type(new_packet)is Packet,'exact disposable component types')
        self.session=session;self._owner=session.owner;self._scope=session.scope;self._lineage=self._scope._lease
        self._frame=frame;self._packet=old_packet;self._expected=new_packet
        self._new_spans=frame_ids(new_frame,session.encoder.vocab_size)
        self._role=role;self._generation=0;self._pending=None;self._restore=None
        self._reg=Registrar(session);self._consumed=False
        req(frame.encoder is session.encoder and role in ROLES,'same pinned native encoder/role')
        self._validate_pair(old_packet,new_packet,self._new_spans)
        req(old_packet.scope_key in session._entries and new_packet.scope_key not in session._entries,'old committed/new pending occurrence')
        req(self._same_current_frame(old_packet),'exact old source/role frame')
        self._permit=Permit(0,role,old_packet.witness,new_packet.witness,session.registry.epoch,frame.snapshot()[-32:].hex(),
                            digest(jam(self._new_spans)))

    @property
    def generation(self):return self._generation
    def _check_owner(self,owner):
        self._scope.check(owner)
        req(owner is self._owner and self.session.scope is self._scope and self._scope._lease is self._lineage,'same actual PilotScope lineage')
    def _validate_packet(self,p):
        self.session._validate(self._owner,p)
        req(p.receipt.role==self._role and p.receipt.source_class=='p74-recipient-span','same literal role/source class')
    def _same_current_frame(self,p):
        state=self._frame._state
        return state.source==p.full_ids and state.spans[ROLES.index(self._role)]==p.selected_ids
    def _validate_pair(self,old,new,spans):
        self._check_owner(self._owner);self._validate_packet(old);self._validate_packet(new)
        req(old.receipt.scope!=new.receipt.scope and old.scope_key!=new.scope_key and old.receipt.occurrence_id!=new.receipt.occurrence_id,'new independent enrolled event; no in-place same-scope revision')
        req(old.full_ids!=new.full_ids and old.selected_ids!=new.selected_ids,'distinct exact source and changed literal span')
        req(self._same_current_frame(old),'current role/source span not same old occurrence')
        role_i=ROLES.index(self._role)
        req(spans[role_i]==new.selected_ids,'new role slot does not match exact observed span')
        req([i for i in range(len(ROLES))if spans[i]!=self._frame._state.spans[i]]==[role_i],'one authorized role only')
    def _snap(self):
        # Bank/ticket snapshots own tensor bytes, role canonical snapshot includes payload+pin.
        return Snapshot(capture_bank(self._owner),self.session.rows,tuple(self.session._entries.items()),
                        self._frame.snapshot(),self._frame.restore_ticket_fixture(),self._packet,
                        self.session.snapshot(),self._lineage,self.session.registry.epoch)
    def payload(self):
        """Diagnostics only; role snapshots and session hashes are not grants."""
        return (self.session.snapshot(),self._frame.snapshot(),self._packet.witness)
    def _check_snapshot(self,snap):
        req(snap.lineage is self._lineage and snap.registry_epoch==self.session.registry.epoch,'same snapshot lease/epoch')
        self._validate_packet(snap.packet)
        req(snap.bank.digest()==snap.session_snapshot[0],'snapshot Bank pin')
        req(len(snap.rows)==len(snap.entries)==len(snap.bank.w_ca3_attractors),'snapshot cardinality')
        entries=dict(snap.entries)
        for i,row in enumerate(snap.rows):
            e=entries[(row.receipt.scope,row.receipt.occurrence_id)]
            req(e.row==i and e.row_sha==row_sha(snap.bank,i) and e.packet.receipt==row.receipt and torch.equal(torch.from_numpy(row.query.copy()),snap.bank.w_ca3_attractors[i]),'snapshot row/pointer pin')
        req(tuple(sorted((k,e.row,e.row_sha,e.packet.witness,e.vector_sha)for k,e in entries.items()))==snap.session_snapshot[1]
            and tuple(r.receipt.occurrence_id for r in snap.rows)==snap.session_snapshot[2],'snapshot ledger pin')
        restored=RoleFrame.restore(self._frame.encoder,self._frame.kernel,self._frame.mode,snap.frame,snap.frame_ticket)
        req(restored._state.source==snap.packet.full_ids and restored._state.spans[ROLES.index(self._role)]==snap.packet.selected_ids,'restored role/source span')
        return restored
    def _install_snap(self,snap,*,inject=None):
        restored=self._check_snapshot(snap)
        for k in FIELDS:setattr(self._owner,k,getattr(snap.bank,k).detach().clone())
        self.session.rows=snap.rows;self.session._entries=dict(snap.entries)
        if inject=='after_restore_bank':raise ValueError('injected partial paired restore')
        self._frame=restored;self._packet=snap.packet
        req(self.payload()==(snap.session_snapshot,snap.frame,snap.packet.witness),'paired restoration exact')
    def permit_fixture(self):
        """Returns sole exact fixture permit, not a production authority token."""
        req(not self._consumed,'fixture permit consumed')
        return self._permit
    def _permit_check(self,permit,packet,spans):
        req(type(permit)is Permit and permit is self._permit and not self._consumed,'exact unused fixture permit')
        req(packet is self._expected and spans==self._new_spans,'exact predeclared packet/frame')
        req(permit.generation==self._generation and permit.role==self._role and permit.old_witness==self._packet.witness and permit.new_witness==packet.witness
            and permit.registry_epoch==self.session.registry.epoch and permit.old_role_pin==self._frame.snapshot()[-32:].hex()
            and permit.new_frame_sha==digest(jam(spans)), 'fixture version/current role pin')
        self._validate_pair(self._packet,packet,spans)
    def begin(self,owner,permit,packet,frame,*,inject=None):
        self._check_owner(owner)
        req(self._pending is None,'one paired pending transaction')
        spans=frame_ids(frame,self.session.encoder.vocab_size);self._permit_check(permit,packet,spans)
        before=self.payload();snap=self._snap()
        pnd=self._reg.begin(owner,packet)
        try:
            if inject=='after_bank_stage':raise ValueError('injected private stage failure')
            req(pnd.stage.execution_permitted is False,'pending cannot execute')
            proposed=RoleFrame.restore(self._frame.encoder,self._frame.kernel,self._frame.mode,snap.frame,snap.frame_ticket)
            # P63 convenience ticket used only after explicit exact-Packet/source/role checks.
            n=proposed.edit(proposed.edit_ticket_fixture(self._role,packet.full_ids,frame),packet.full_ids,frame)
            req(proposed._state.source==packet.full_ids and proposed._state.spans[ROLES.index(self._role)]==packet.selected_ids,'edited exact role span')
            req(self.payload()==before,'private pair stage leaked committed state')
        except BaseException:
            self._reg.cancel(owner,pnd);req(self.payload()==before,'stage refusal mutated payload');raise
        token=PendingToken(self._generation)
        self._pending=(token,pnd,proposed,proposed.snapshot(),snap,n)
        return token
    def _check_pending(self,owner,permit,token):
        self._check_owner(owner)
        req(self._pending is not None and type(token)is PendingToken and token is self._pending[0] and token.generation==self._generation,'current exact paired pending token')
        _,pnd,proposed,pin,snap,n=self._pending
        self._permit_check(permit,pnd.packet,self._new_spans)
        req(self.payload()==(snap.session_snapshot,snap.frame,snap.packet.witness),'pair payload changed while pending')
        self._reg._check(owner,pnd)
        req(proposed.snapshot()==pin and proposed._state.source==pnd.packet.full_ids and proposed._state.spans==self._new_spans,'proposed role frame changed')
        return pnd,proposed,snap,n
    def cancel(self,owner,permit,token):
        pnd,_,snap,_=self._check_pending(owner,permit,token)
        self._reg.cancel(owner,pnd);self._pending=None;self._consumed=True
        req(self.payload()==(snap.session_snapshot,snap.frame,snap.packet.witness),'pair cancellation mutated payload')
    def discard_stale(self,owner,token):
        self._check_owner(owner)
        req(self._pending is not None and token is self._pending[0],'exact stale pending token')
        self._reg.discard_stale();self._pending=None;self._consumed=True
    def commit(self,owner,permit,token,*,authorize_fixture=False,inject=None):
        pnd,proposed,snap,n=self._check_pending(owner,permit,token)
        req(authorize_fixture is True,'explicit disposable paired commit')
        before=self.payload();generation=self._generation
        self._consumed=True
        try:
            entry=self._reg.commit(owner,pnd,authorize=True,inject_failure=inject=='after_bank_fields')
            if inject=='after_bank_commit':raise ValueError('injected after native bank commit')
            self._frame=proposed;self._packet=pnd.packet
            if inject=='after_role_commit':raise ValueError('injected after role frame commit')
            req(self._same_current_frame(self._packet) and self.session.registry.current(self._packet.receipt),'post pair current exact source')
            req(entry.packet is self._packet and entry.row==len(self.session.rows)-1 and entry.vector_sha==tsha(self.session.anchor(self._packet)),'post exact projected anchor')
            req(all(row_sha(owner,j)==row_sha(snap.bank,j)for j in range(len(snap.rows))),'old physical bank row overwritten')
        except BaseException:
            self._reg.discard_stale();self._install_snap(snap);self._pending=None
            req(self.payload()==before and self._generation==generation,'paired failed commit rollback')
            raise
        self._pending=None;self._generation+=1
        rt=RestoreToken(self._generation)
        self._restore=(rt,snap,self.payload())
        return rt,entry,n
    def restore(self,owner,token,*,authorize_fixture=False,inject=None):
        self._check_owner(owner)
        req(self._pending is None and self._restore is not None and type(token)is RestoreToken and token is self._restore[0]
            and token.generation==self._generation and self.payload()==self._restore[2],'current exact paired restore token/state')
        req(authorize_fixture is True,'explicit disposable paired restore')
        before=self._snap();old=self._restore[1]
        # Check both old/new enrollment current; never roll back registry revocation.
        self._check_snapshot(old)
        try:self._install_snap(old,inject=inject)
        except BaseException:
            self._install_snap(before);raise
        self._restore=None;self._generation+=1
        # The computational frame epoch reverts; bridge generation and consumed
        # permit are intentionally monotonic, so old paired tickets cannot replay.
        req(self._consumed,'fixture consumption lost by restore')
    def frame_read(self,owner,generation,packet,role):
        self._check_owner(owner)
        req(type(generation)is int and generation==self._generation and packet is self._packet and self._same_current_frame(packet),'current bridge generation/source')
        self._validate_packet(packet)
        return self._frame.read(self._frame.owner,self._frame.epoch,role)
    def bank_read(self,owner,packet,*,full_sdr=False):
        self._check_owner(owner)
        # Native P58 scoped read is diagnostic, requires enrolled current row.
        # Neither the similarity score nor this return value grants execution.
        return {'observed':self.session.scoped_read(owner,packet,full_sdr=full_sdr),'execution_permitted':False}

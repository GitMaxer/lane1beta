"""M00/M14 read-only witness join. P58/P64 source registration never becomes a native grant.

P58 Bank and native DendriticPlateauMatrixReadout are different owners/scopes.
This join requires exact same enrolled source occurrence AND independent current
native row/fact/edge/acquisition evidence; no row transfer or output authority.
"""
from dataclasses import dataclass
import hashlib,json
from pathlib import Path
import registration as reg
from pending import Registrar, Pending
from writer import Bank
from reader import ReadLease, Decision
from trace_bank import TraceEvent, FactTraceBank
from relation_query import RelationQuery
from relation_token import TokenFrame
from gate import SourceBoundary
from ziwago.organism.trainer_handoff import data_sha256

def req(v,m):
    if not v:raise ValueError(m)
@dataclass(frozen=True)
class Witness:
    valid:bool
    reason:str
    source_row:int|None=None
    native_row:int|None=None
    source_witness:str|None=None
    acquisition_event_id:str|None=None
    execution_permitted:bool=False
    recovery_permitted:bool=False
    acquisition_permitted:bool=False

def deny(reason):return Witness(False,reason)

def verify_helpers():
    pins=json.loads(Path(__file__).with_name('source_pins.json').read_text())
    import pending,gate,component
    for name,m in [('p58_registration',reg),('p64_pending',pending),('p60_gate',gate),('p60_component',component)]:
        req(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==pins[name],'exact donor helper '+name)

class EvidenceJoin:
    """Single exact evidence evaluation; positive is NOT transferable permission."""
    def __init__(self,session,owner,packet,entry,query=None,frame=None,syntax=None,context=None,acquired=None):
        self.session=session;self.owner=owner;self.packet=packet;self.entry=entry
        self.query=query;self.frame=frame;self.syntax=syntax;self.context=context;self.acquired=acquired;self.used=False
    def _registered(self):
        s=self.session;p=self.packet;e=self.entry
        req(type(s)is reg.Session and type(self.owner)is Bank and s.owner is self.owner,'EXACT_SOURCE_BANK_OWNER')
        req(type(p)is reg.Packet and type(e)is reg.Entry and e.packet is p,'EXACT_COMMITTED_SOURCE_ENTRY')
        s._validate(self.owner,p)
        req(s._entries.get(p.scope_key)is e,'CURRENT_ENTRY_IDENTITY')
        req(0<=e.row<len(s.rows)and s.rows[e.row].receipt is p.receipt,'CURRENT_SOURCE_OCCURRENCE_ROW')
        req(reg.row_sha(self.owner,e.row)==e.row_sha and reg.tsha(s.anchor(p))==e.vector_sha,'CURRENT_REGISTERED_ROW_BYTES')
        # Native Bank ReadLease is a component read and dies here; never used by native fact owner.
        before=s.snapshot();read=s.scoped_read(self.owner,p)
        req(read[0]==e.row and read[1]==e.vector_sha and s.snapshot()==before,'ACTUAL_SOURCE_BANK_READ')
        return before
    def _native(self):
        q=self.query;f=self.frame;p=self.packet;e=self.acquired
        req(type(q)is RelationQuery and type(f)is TokenFrame,'INDEPENDENT_NATIVE_QUERY_FRAME_REQUIRED')
        w=q.writer
        # Direct owner/scope transfer is prohibited. Same exact occurrence object and
        # Registry lineage only; independently issued native lease/decision required.
        req(w.registry is self.session.registry and q.receipt is p.receipt and f.source_id==p.receipt.source_id,'EXACT_SHARED_OCCURRENCE_REGISTRY')
        req(q.prompt_ids==p.full_ids and q.event.raw==p.receipt.raw and q.source_scope.cue is p.receipt,'EXACT_NATIVE_BPE_OCCURRENCE')
        req(tuple(q.source_scope._spans[p.receipt.role])==p.selected_ids,'EXACT_NATIVE_LITERAL_TOKEN_SITES')
        req(w.ro is not self.owner and q.lease._scope is w.scope and q.lease._scope is not self.session.scope,'INDEPENDENT_NATIVE_OWNER_LEASE')
        req(type(q.lease)is ReadLease and type(q.selected)is Decision and q.selected.authority and not q.selected.execution_permitted and q.selected.receipt is not None,'CURRENT_NATIVE_SELECTED_ROW')
        req(q.selected.receipt.occurrence_id==p.receipt.occurrence_id and q.selected.receipt.input_raw_sha256==p.receipt.raw_sha and q.selected.receipt.registry_epoch==p.source_epoch,'EXACT_NATIVE_OCCURRENCE_RECEIPT')
        row,_,_=q.lease.resolve(w.ro,q.selected.vector,q.selected.receipt)
        req(type(row)is int and row==q.selected.receipt.row,'CURRENT_NATIVE_ROW_RESOLUTION')
        req(type(w.fact_bank)is FactTraceBank and type(e)is TraceEvent,'INDEPENDENT_ACTUAL_ACQUISITION_RECEIPT_REQUIRED')
        req(w.fact_bank._events.get(e.event_id)is e,'EXACT_ISSUED_ACQUISITION_OBJECT')
        cue=w.cues.get(p.receipt.source_id)
        req(cue is not None and cue.anchor is p.receipt and cue.fact==e.cue.fact and e.row==row,'ACQUISITION_FACT_SCOPE_ROW_MISMATCH')
        req(e.cue.anchor.scope==p.receipt.scope and any(x is e for x in w.fact_bank._facts.get((row,cue.fact),())),'CURRENT_NATIVE_FACT_REGISTRATION')
        req(w.fact_bank._annotation(e.cue,e.annotation_id,row),'CURRENT_POSITIVE_ACQUISITION_ANNOTATION')
        # Native independent actual fact/edge and acquired-prefix check is performed
        # by P60 current source boundary; no adapter inspects trace payload.
        return row
    def check(self):
        if self.used:return deny('DUPLICATE_WITNESS_CHECK')
        self.used=True
        try:
            before=self._registered()
            row=self._native()
            q=self.query
            result=SourceBoundary(q.core,q,self.frame,self.syntax,self.context).authorize()
            if not result.admitted:return deny('NATIVE_'+result.reason)
            req(self._registered()==before and self._native()==row,'STALE_AFTER_NATIVE_READ')
            return Witness(True,'JOINT_SOURCE_OCCURRENCE_AND_INDEPENDENT_NATIVE_FACT_WITNESS',
                           self.entry.row,row,self.packet.witness,self.acquired.event_id)
        except (ValueError,RuntimeError,AttributeError,TypeError,KeyError,IndexError) as err:
            # Distinct bounded categories; do not treat malformed object as authority.
            return deny(str(err).split('\n')[0][:140] or 'MALFORMED_OR_STALE_WITNESS')

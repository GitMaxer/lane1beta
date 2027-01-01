"""P88 two existing exact component packets, source-bound envelope only.
No native registration authority or new tokenization; no learned/physical path.
"""
from dataclasses import dataclass,asdict
import hashlib,struct,json
from sidecar import Sidecar,ScopeTicket,require,sha,jam
import compact
from lifecycle import RoleFrame,RestoreTicket,sha_token_ids,native

MAGIC=b'P88\x01';MAX_LEX=80_000;MAX_ROLE=60_000
MODES=('canonical_dense','compact_packed')

class DenseKernelPin:
    """Dense P63 only needs exact operator digest, not packed coordinate maps."""
    def __init__(self):self.operator_sha=native.operator_sha256()
    nbytes=0

@dataclass(frozen=True)
class Ticket:
    mode:str
    source:ScopeTicket
    role:RestoreTicket
    envelope_pin:str


def same_source(side,role):
    require(type(side)is Sidecar and type(role)is RoleFrame,'typed paired source and role frame')
    rt=role.restore_ticket_fixture()
    require(side.scope==role.owner==rt.owner and sha_token_ids(side.ids)==rt.source_sha,'same scope/ordered BPE source required')
    return rt


def build(side,role,mode):
    require(mode in MODES,'composite format')
    reqfmt='delta'if mode=='canonical_dense'else 'packed'
    require(role.mode==reqfmt,'exact role mode')
    rt=same_source(side,role);st=side.ticket_fixture()
    a=side.packet()if mode=='canonical_dense'else compact.pack(side);b=role.snapshot()
    require(0<len(a)<=MAX_LEX and 0<len(b)<=MAX_ROLE,'bounded nested envelopes')
    body=MAGIC+bytes([MODES.index(mode)])+struct.pack('>II',len(a),len(b))+a+b
    digest=hashlib.sha256(body).digest();packet=body+digest
    return packet,Ticket(mode,st,rt,digest.hex()),len(a),len(b)


def restore(codec,encoder,kernel,packet,ticket):
    require(type(ticket)is Ticket and ticket.mode in MODES and type(packet)is bytes and len(MAGIC)+1+8+32<len(packet)<=MAX_LEX+MAX_ROLE+64,'bounded composite ticket/bytes')
    body,receipt=packet[:-32],packet[-32:];require(body.startswith(MAGIC)and hashlib.sha256(body).digest()==receipt and receipt.hex()==ticket.envelope_pin,'exact composite envelope digest')
    p=len(MAGIC);mode=body[p];require(mode<len(MODES)and MODES[mode]==ticket.mode,'expected composite mode')
    na,nb=struct.unpack('>II',body[p+1:p+9]);p+=9
    require(0<na<=MAX_LEX and 0<nb<=MAX_ROLE and p+na+nb==len(body),'exact nested extent')
    a,b=body[p:p+na],body[p+na:]
    if ticket.mode=='canonical_dense':side=Sidecar.restore(codec,a,ticket.source);role=RoleFrame.restore(encoder,kernel,'delta',b,ticket.role)
    else:side=compact.restore(codec,a,ticket.source);role=RoleFrame.restore(encoder,kernel,'packed',b,ticket.role)
    require(same_source(side,role)==ticket.role and side.ticket_fixture()==ticket.source,'canonical nested source/role identity')
    rebuilt,actual,_,_=build(side,role,ticket.mode);require(rebuilt==packet and actual==ticket,'byte exact composite restore')
    return side,role


def ticket_bytes(ticket):return len(jam(asdict(ticket)))


def phrase_support(side,span,sites):
    """Exact held grammar's declared actor/recipient support; not a parser/grant.

    Compare complete lexical phrase over the given physical-support sites. A
    partial BPE word does not acquire token IDs by decoding its word-only bytes.
    """
    require(tuple(side.ids[i]for i in sites)==tuple(span)and tuple(range(sites[0],sites[-1]+1))==tuple(sites),'declared role support sites')
    a,b=side.token_ends[sites[0]],side.token_ends[sites[-1]+1]
    raw=side.presented[a:b];left=len(raw)-len(raw.lstrip(b' \t\r\n'));right=len(raw.rstrip(b' \t\r\n'))
    require(left<right,'nonempty declared lexical phrase')
    view=side.by_range(a+left,a+right,'grapheme',side.ticket_fixture())
    units=[u for u in side.units if u.start>=view.start and u.end<=view.end]
    require(units and units[0].start==view.start and units[-1].end==view.end and units[0].kind==units[-1].kind=='lexeme' and all(u.kind in ('lexeme','space')for u in units),'complete declared lexical phrase')
    require(tuple(x.token_ordinal for x in view.token_slices)==tuple(sites),'P73 exact support ordinals')
    return view.token_ids is not None

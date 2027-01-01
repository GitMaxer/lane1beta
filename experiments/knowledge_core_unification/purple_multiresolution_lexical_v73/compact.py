"""Optional exact transport for P73 canonical immutable sidecar."""
from __future__ import annotations
import hashlib,struct
from sidecar import Sidecar,ScopeTicket,MODES,POLICY,MAX_TOKENS,MAX_BYTES,require,sha,hex64
MAGIC=b'P73C\x01'
KINDS=('none','native_q','history_seal')
MAX_FRAME=MAX_TOKENS*2+MAX_BYTES+1024


def pack(side):
    require(type(side)is Sidecar,'exact sidecar')
    scope=side.scope.encode('ascii')
    body=MAGIC+bytes([MODES.index(side.mode),KINDS.index(side.witness_kind)])+bytes.fromhex(side.codec.pin)+bytes.fromhex(sha(POLICY.encode()))
    body+=struct.pack('>HH',len(scope),len(side.ids))+scope+struct.pack('<'+'H'*len(side.ids),*side.ids)
    if side.mode=='flat_prefix':
        left=side.original[:side.source_left];right=side.original[side.source_right:]
        body+=struct.pack('>II',len(left),len(right))+left+right
    if side.witness_sha is not None:body+=bytes.fromhex(side.witness_sha)
    require(len(body)+32<=MAX_FRAME,'bounded compact frame')
    return body+hashlib.sha256(body).digest()


class Cursor:
    def __init__(self,x):self.x=x;self.p=0
    def take(self,n):
        require(type(n)is int and 0<=n<=len(self.x)-self.p,'bounded compact field');r=self.x[self.p:self.p+n];self.p+=n;return r
    def finish(self):require(self.p==len(self.x),'exact compact extent')


def restore(codec,data,ticket):
    require(type(ticket)is ScopeTicket and type(ticket.scope)is str and hex64(ticket.packet_pin),'expected canonical source scope/pin')
    require(type(data)is bytes and len(MAGIC)+2+64+4+32<len(data)<=MAX_FRAME,'bounded compact bytes')
    body,pin=data[:-32],data[-32:];require(hashlib.sha256(body).digest()==pin,'compact integrity digest')
    c=Cursor(body);require(c.take(len(MAGIC))==MAGIC,'compact version')
    m,k=c.take(2);require(m<len(MODES)and k<len(KINDS),'exact compact enums')
    mode,kind=MODES[m],KINDS[k]
    require(c.take(32).hex()==codec.pin and c.take(32).hex()==sha(POLICY.encode()),'current codec and Unicode policy')
    ns,n=struct.unpack('>HH',c.take(4));require(0<ns<=256 and 0<n<=MAX_TOKENS,'bounded scope and IDs')
    try:scope=c.take(ns).decode('ascii','strict')
    except UnicodeDecodeError as e:raise ValueError('ASCII record scope')from e
    require(scope==ticket.scope,'exact expected canonical scope')
    ids=list(struct.unpack('<'+'H'*n,c.take(2*n)));_,presented,_=codec.observed(ids)
    original=None
    if mode=='exact':original=presented
    elif mode=='flat_prefix':
        nl,nr=struct.unpack('>II',c.take(8));require(nl+nr<=MAX_BYTES and presented.startswith(b' '),'bounded preserved typography edges')
        original=c.take(nl)+presented[1:]+c.take(nr)
        require(len(original)<=MAX_BYTES,'bounded reconstructed original')
    witness=None if kind=='none'else c.take(32).hex();c.finish()
    obj=Sidecar(codec,ids,original,mode,scope,kind,witness)
    require(obj.packet_pin==ticket.packet_pin and pack(obj)==data,'exact expected canonical packet and compact re-encoding')
    return obj

"""Variable-width persistent candidate payloads (not a production HKB index).

A row with any qualified or under-threshold fine support keeps 512D; otherwise
256D is sufficient. No information-bearing support counts are discarded. The
index reconstructs transient NumPy arrays on request; resident runtime memory
is not equivalent to serialized payload size.
"""
from dataclasses import dataclass
import struct
import numpy as np
from .space import State,Prototype,Bank,PIN,frozen


@dataclass(frozen=True)
class Record:
    identity:str
    width:int
    payload:bytes
    support:bytes
    receipts:tuple
    def restore(self):
        s=State.from_payload(self.width,self.payload,self.receipts,schema_pin=PIN);n=self.width//64
        if len(self.support)!=self.width*2:raise ValueError('malformed group support')
        counts=np.zeros((8,64),np.int16);counts[:n]=np.frombuffer(self.support,dtype='<u2').reshape(n,64)
        return Prototype(self.identity,s,counts)
    def serialized_bytes(self):
        # Concrete wire envelope: width u16, identity length u16, UTF8 id,
        # state payload, support u16, chart-present u8 + present 32-byte pins.
        ident=self.identity.encode('utf8');pins=b''.join(bytes.fromhex(r) for r in self.receipts if r is not None)
        mask=sum(1<<i for i,r in enumerate(self.receipts) if r is not None)
        return struct.pack('<HH',self.width,len(ident))+ident+self.payload+self.support+bytes((mask,))+pins


class Store:
    def __init__(self,prototypes):
        if not isinstance(prototypes,(list,tuple)) or not 1<=len(prototypes)<=4096 or any(type(p) is not Prototype for p in prototypes) or len({p.identity for p in prototypes})!=len(prototypes):raise ValueError('distinct bounded candidate rows')
        rows=[]
        for p in prototypes:
            width=512 if p.state.known[4:].any() or p.support[4:].any() else 256;n=width//64
            rows.append(Record(p.identity,width,p.state.payload(width),p.support[:n].astype('<u2',copy=False).tobytes(),p.state.receipts[:n]))
        self.rows=tuple(rows)
    def restore(self):return tuple(r.restore() for r in self.rows)
    def index(self,metric=None):return Bank(self.restore(),metric)
    def to_bytes(self):
        records=[r.serialized_bytes() for r in self.rows]
        return bytes.fromhex(PIN)+struct.pack('<I',len(records))+b''.join(struct.pack('<I',len(r))+r for r in records)
    @classmethod
    def from_bytes(cls,data):
        if type(data) is not bytes or len(data)<36 or data[:32]!=bytes.fromhex(PIN):raise ValueError('exact packed-store schema')
        n=struct.unpack_from('<I',data,32)[0]
        if not 1<=n<=4096:raise ValueError('bounded row count')
        off=36;prototypes=[]
        for _ in range(n):
            if off+4>len(data):raise ValueError('truncated row header')
            size=struct.unpack_from('<I',data,off)[0];off+=4;end=off+size
            if end>len(data) or size<5:raise ValueError('truncated row')
            w,ni=struct.unpack_from('<HH',data,off);off+=4
            if w not in (256,512) or not 1<=ni<=1024:raise ValueError('row width or identity length')
            npayload=w*4+w//8;nsupport=w*2
            if off+ni+npayload+nsupport+1>end:raise ValueError('truncated row content')
            name=data[off:off+ni].decode('utf8');off+=ni
            payload=data[off:off+npayload];off+=npayload
            support=data[off:off+nsupport];off+=nsupport
            mask=data[off];off+=1
            if mask>> (w//64):raise ValueError('invalid receipt mask')
            receipts=[]
            for i in range(w//64):
                if mask&(1<<i):
                    if off+32>end:raise ValueError('truncated receipt')
                    receipts.append(data[off:off+32].hex());off+=32
                else:receipts.append(None)
            if off!=end:raise ValueError('row trailing bytes')
            prototypes.append(Record(name,w,payload,support,tuple(receipts)).restore())
        if off!=len(data):raise ValueError('store trailing bytes')
        restored=cls(prototypes)
        if restored.to_bytes()!=data:raise ValueError('noncanonical row width or envelope')
        return restored
    def stats(self):
        # 32-byte schema pin for one versioned store, 4-byte row count and
        # 4-byte row length per record, actual per-row payload and metadata.
        counts={str(w):sum(r.width==w for r in self.rows) for w in (256,512)}
        total=len(self.to_bytes())
        # Same exact rows forced to width 512; extra absent charts cost
        # 256 float32, 256 mask bits, 256 uint16 support, no extra pins.
        dense=total+counts['256']*(256*4+32+256*2)
        return dict(rows=len(self.rows),widths=counts,serialized_bytes=total,equivalent_all_512_bytes=dense,bytes_avoided=dense-total)

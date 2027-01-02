"""Optional compact exact source-ID/group lineage, independent of G08/G11.

Shared append-only dictionaries hold exact UTF-8 bytes in front-coded pages.
Immutable handles hold compact consumed membership bitsets pinned to the owner's
exact prefix generation. Existing handle indices stay stable as new dictionary
pages append; a different content prefix/version is refused. Exact byte equality
(not a fingerprint, Bloom filter, or hash collision) decides membership/replay.
This component authenticates no HKB fact or source independence; caller assigns
source IDs and correlated groups and qualifies their receipts separately.
"""
from __future__ import annotations
from dataclasses import dataclass
import bisect,hashlib,json,struct
from typing import Iterable


def _string(value):
    if not isinstance(value,str) or not value.strip():raise ValueError('nonempty exact source string required')
    return value.encode('utf-8',errors='strict')


def _values(values,*,unique=False):
    raw=tuple(values)
    if not raw:raise ValueError('at least one source string required')
    # Canonical plain str from exact UTF-8 bytes, not a caller's overloaded
    # hash/equality method. No Unicode normalization or case folding.
    out=tuple(_string(value).decode('utf-8') for value in raw)
    if unique and len(set(out))!=len(out):raise ValueError('duplicate evidence ID within batch')
    return out


def _varint(n):
    out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)


def _read_varint(data,pos):
    value=0;shift=0
    while pos<len(data) and shift<64:
        b=data[pos];pos+=1;value|=(b&127)<<shift
        if b<128:return value,pos
        shift+=7
    raise ValueError('invalid front-code length')


def _prefix(a,b):
    n=min(len(a),len(b));i=0
    while i<n and a[i]==b[i]:i+=1
    return i


def _entry(data,pos,previous):
    shared,pos=_read_varint(data,pos);length,pos=_read_varint(data,pos)
    if shared>len(previous) or pos+length>len(data):raise ValueError('invalid front-coded entry')
    return previous[:shared]+data[pos:pos+length],pos+length


@dataclass(frozen=True,eq=False,init=False)
class _FrontPage:
    data:bytes
    restarts:tuple[int,...]
    count:int
    block:int
    lo:bytes
    hi:bytes
    digest:bytes

    def __init__(self,values:Iterable[bytes],block:int):
        keys=sorted(set(values))
        if not keys or not isinstance(block,int) or isinstance(block,bool) or block<2:raise ValueError('nonempty page and restart interval required')
        data=bytearray();offset=[];previous=b''
        for i,key in enumerate(keys):
            if not isinstance(key,bytes) or not key or not key.decode('utf-8').strip():raise ValueError('invalid exact UTF-8 page key')
            if i%block==0:
                offset.append(len(data));shared=0
            else:shared=_prefix(previous,key)
            tail=key[shared:];data.extend(_varint(shared));data.extend(_varint(len(tail)));data.extend(tail);previous=key
        if len(data)>=2**32:raise ValueError('front-code page exceeds uint32 restart range')
        data=bytes(data);offset=tuple(offset);h=hashlib.sha256();h.update(struct.pack('<QQ',len(keys),block));h.update(struct.pack('<'+'I'*len(offset),*offset));h.update(data)
        for name,value in (('data',data),('restarts',offset),('count',len(keys)),('block',block),('lo',keys[0]),('hi',keys[-1]),('digest',h.digest())):object.__setattr__(self,name,value)

    @property
    def encoded_nbytes(self):
        # Data, exact uint32 restart table, count/block, digest, cached range.
        return len(self.data)+4*len(self.restarts)+16+32+len(self.lo)+len(self.hi)

    def _restart_key(self,block):return _entry(self.data,self.restarts[block],b'')[0]

    def find(self,key:bytes):
        if key<self.lo or key>self.hi:return None
        low=0;high=len(self.restarts)
        while low<high:
            mid=(low+high)//2
            if self._restart_key(mid)<=key:low=mid+1
            else:high=mid
        block=low-1;pos=self.restarts[block];old=b''
        for i in range(block*self.block,min((block+1)*self.block,self.count)):
            old,pos=_entry(self.data,pos,old)
            if old==key:return i
            if old>key:return None
        return None

    def at(self,index:int):
        if not 0<=index<self.count:raise IndexError('page index out of bounds')
        block=index//self.block;pos=self.restarts[block];old=b''
        for _ in range(block*self.block,index+1):old,pos=_entry(self.data,pos,old)
        return old

    def keys(self):
        pos=0;old=b''
        for i in range(self.count):
            if i%self.block==0:old=b''
            old,pos=_entry(self.data,pos,old);yield old


@dataclass(frozen=True,eq=False,init=False)
class _Dictionary:
    pages:tuple[_FrontPage,...]
    starts:tuple[int,...]
    count:int
    block:int

    def __init__(self,block):
        if not isinstance(block,int) or isinstance(block,bool) or block<2:raise ValueError('restart interval must be >=2')
        object.__setattr__(self,'pages',());object.__setattr__(self,'starts',());object.__setattr__(self,'count',0);object.__setattr__(self,'block',block)

    def _appended(self,page):
        # Internal path only: append() already compared every exact key against
        # all prior pages, preventing any duplicate dictionary entry/index.
        result=object.__new__(_Dictionary)
        object.__setattr__(result,'pages',self.pages+(page,));object.__setattr__(result,'starts',self.starts+(self.count,));object.__setattr__(result,'count',self.count+page.count);object.__setattr__(result,'block',self.block)
        return result

    @property
    def encoded_nbytes(self):return sum(p.encoded_nbytes for p in self.pages)+8*len(self.starts)+16

    def lookup_bytes(self,key):
        for start,page in zip(self.starts,self.pages):
            found=page.find(key)
            if found is not None:return start+found
        return None

    def lookup(self,value):return self.lookup_bytes(_string(value))

    def lookup_many(self,values):
        # Small point lookups use restart search. Bulk update scans compressed
        # pages with a temporary set of *requested exact bytes only*; no full
        # permanent dictionary hash index and no approximate key fingerprint.
        keys={_string(value):value for value in values};result={}
        if len(keys)<64:
            for k,value in keys.items():
                index=self.lookup_bytes(k)
                if index is not None:result[value]=index
            return result
        pending=set(keys)
        for start,page in zip(self.starts,self.pages):
            for index,key in enumerate(page.keys()):
                if key in pending:
                    result[keys[key]]=start+index;pending.remove(key)
                    if not pending:return result
        return result

    def append_with_lookup(self,values,found):
        # `found` comes only from exact internal lookup_many. Share it with the
        # transaction preflight instead of scanning compressed pages twice.
        new=sorted({x for x in values if x not in found},key=_string)
        if not new:return self,None,found
        p=_FrontPage((_string(x) for x in new),self.block)
        resolved=dict(found);resolved.update((x,self.count+i) for i,x in enumerate(new))
        return self._appended(p),p.digest,resolved

    def at(self,index):
        if not isinstance(index,int) or isinstance(index,bool) or not 0<=index<self.count:raise IndexError('dictionary index out of bounds')
        p=bisect.bisect_right(self.starts,index)-1
        return self.pages[p].at(index-self.starts[p]).decode('utf-8')

    def keys(self):
        for p in self.pages:
            for k in p.keys():yield k.decode('utf-8')


def _bit_has(bits,index):return index//8<len(bits) and bool(bits[index//8]&(1<<(index%8)))


def _bit_add(bits,indices):
    indices=tuple(indices)
    if not indices:return bits
    n=max(len(bits),max(indices)//8+1);out=bytearray(n);out[:len(bits)]=bits
    for i in indices:out[i//8]|=1<<(i%8)
    return bytes(out).rstrip(b'\x00')


def _bit_valid(bits,count):
    if not isinstance(bits,bytes) or (bits and bits[-1]==0):return False
    if not bits:return True
    return (len(bits)-1)*8+bits[-1].bit_length()<=count


@dataclass(frozen=True)
class LineageHandle:
    source_version:str
    generation:int
    prefix_digest:bytes
    evidence_bits:bytes
    group_bits:bytes

    @property
    def evidence_count(self):return sum(x.bit_count() for x in self.evidence_bits)

    @property
    def group_count(self):return sum(x.bit_count() for x in self.group_bits)

    @property
    def encoded_nbytes(self):return len(self.evidence_bits)+len(self.group_bits)+32+8+len(self.source_version.encode('utf-8'))+16


@dataclass(frozen=True)
class _Generation:
    evidence_count:int
    group_count:int
    digest:bytes


@dataclass(frozen=True,eq=False,init=False)
class LineageOwner:
    """Version-pinned shared exact source dictionary, append-only stable IDs."""
    source_version:str
    _evidence:_Dictionary
    _groups:_Dictionary
    _history:tuple[_Generation,...]

    def __init__(self,source_version:str,*,restart:int=16):
        source_version=_string(source_version).decode('utf-8');e=_Dictionary(restart);g=_Dictionary(restart)
        digest=hashlib.sha256(b'GOA-lineage-owner-v1\x00'+_string(source_version)+struct.pack('<Q',restart)).digest()
        object.__setattr__(self,'source_version',source_version);object.__setattr__(self,'_evidence',e);object.__setattr__(self,'_groups',g);object.__setattr__(self,'_history',(_Generation(0,0,digest),))

    @property
    def generation(self):return len(self._history)-1

    @property
    def digest(self):return self._history[-1].digest

    @property
    def evidence_count(self):return self._evidence.count

    @property
    def group_count(self):return self._groups.count

    @property
    def encoded_nbytes(self):
        return self._evidence.encoded_nbytes+self._groups.encoded_nbytes+len(self.source_version.encode('utf-8'))+48*len(self._history)

    def validate(self,handle:LineageHandle):
        if not isinstance(handle,LineageHandle) or handle.source_version!=self.source_version or not isinstance(handle.generation,int) or isinstance(handle.generation,bool) or not 0<=handle.generation<=self.generation:raise ValueError('different source owner/version or unavailable lineage generation')
        p=self._history[handle.generation]
        if p.digest!=handle.prefix_digest or not _bit_valid(handle.evidence_bits,p.evidence_count) or not _bit_valid(handle.group_bits,p.group_count):raise ValueError('lineage handle does not match exact owner prefix')

    def empty_handle(self):return LineageHandle(self.source_version,self.generation,self.digest,b'',b'')

    def _append_prepared(self,e,g,ei,gi):
        ed,eh,ei=self._evidence.append_with_lookup(e,ei);gd,gh,gi=self._groups.append_with_lookup(g,gi)
        if eh is None and gh is None:return self,ei,gi
        h=hashlib.sha256();h.update(b'GOA-lineage-append-v1\x00');h.update(self.digest);h.update(struct.pack('<QQQ',self.generation+1,ed.count,gd.count));h.update(b'E'+(eh if eh is not None else bytes(32)));h.update(b'G'+(gh if gh is not None else bytes(32)))
        out=object.__new__(LineageOwner);object.__setattr__(out,'source_version',self.source_version);object.__setattr__(out,'_evidence',ed);object.__setattr__(out,'_groups',gd);object.__setattr__(out,'_history',self._history+(_Generation(ed.count,gd.count,h.digest()),))
        return out,ei,gi

    def append(self,evidence_ids,source_groups):
        e=_values(evidence_ids,unique=True);g=_values(source_groups)
        out,_,_=self._append_prepared(e,g,self._evidence.lookup_many(e),self._groups.lookup_many(g));return out

    def seen_evidence(self,handle,value):
        self.validate(handle);i=self._evidence.lookup(value);return i is not None and _bit_has(handle.evidence_bits,i)

    def seen_group(self,handle,value):
        self.validate(handle);i=self._groups.lookup(value);return i is not None and _bit_has(handle.group_bits,i)

    def _checked_handles(self,handles):
        handles=tuple(handles)
        if not handles:raise ValueError('at least one lineage handle required')
        for h in handles:self.validate(h)
        return handles

    @staticmethod
    def _refuse_replay(handles,ei,gi):
        for handle in handles:
            if any(_bit_has(handle.evidence_bits,i) for i in ei.values()):raise ValueError('evidence ID already consumed')
            if any(_bit_has(handle.group_bits,i) for i in gi.values()):raise ValueError('source group already consumed')

    def _extend_handles(self,handles,ei,gi):
        # Shared identical handle payloads need not be duplicated across arms.
        cache={};out=[]
        for h in handles:
            next_handle=cache.get(h)
            if next_handle is None:
                next_handle=LineageHandle(self.source_version,self.generation,self.digest,_bit_add(h.evidence_bits,ei.values()),_bit_add(h.group_bits,gi.values()));cache[h]=next_handle
            out.append(next_handle)
        return tuple(out)

    def consume_many(self,handles,evidence_ids,source_groups):
        """Resolve one exact source batch once for multiple independent handles.

        Preflight every handle first so replay on any requested arm refuses the
        atomic joint operation. Call separate consume if arms need independent
        acceptance. No duplicate dictionary decoding per shared source batch.
        """
        handles=self._checked_handles(handles);e=_values(evidence_ids,unique=True);g=tuple(set(_values(source_groups)))
        ei=self._evidence.lookup_many(e);gi=self._groups.lookup_many(g)
        if len(ei)!=len(e) or len(gi)!=len(g):raise ValueError('evidence/group not present in current source owner')
        self._refuse_replay(handles,ei,gi)
        return self._extend_handles(handles,ei,gi)

    def consume(self,handle:LineageHandle,evidence_ids,source_groups):
        return self.consume_many((handle,),evidence_ids,source_groups)[0]

    def append_and_consume_many(self,handles,evidence_ids,source_groups):
        # Atomic preflight resolves existing exact keys once; replay refuses
        # before allocating any proposed page. New keys get stable append IDs,
        # and a failed call cannot mutate the pinned original owner/handles.
        handles=self._checked_handles(handles);e=_values(evidence_ids,unique=True);g=tuple(set(_values(source_groups)))
        ei=self._evidence.lookup_many(e);gi=self._groups.lookup_many(g)
        self._refuse_replay(handles,ei,gi)
        owner,ei,gi=self._append_prepared(e,g,ei,gi)
        return owner,owner._extend_handles(handles,ei,gi)

    def append_and_consume(self,handle,evidence_ids,source_groups):
        owner,handles=self.append_and_consume_many((handle,),evidence_ids,source_groups)
        return owner,handles[0]

    def materialize(self,handle):
        self.validate(handle)
        return (tuple(s for i,s in enumerate(self._evidence.keys()) if _bit_has(handle.evidence_bits,i)),tuple(s for i,s in enumerate(self._groups.keys()) if _bit_has(handle.group_bits,i)))

    def evidence_index(self,value):return self._evidence.lookup(value)
    def group_index(self,value):return self._groups.lookup(value)
    def evidence_at(self,index):return self._evidence.at(index)
    def group_at(self,index):return self._groups.at(index)

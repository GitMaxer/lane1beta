"""Hierarchical role/context-local exact adjacency with conservative HDC filter.

This detached candidate index consumes current observed edge identities, not native
answer contents. A packed snapshot is not a fact grant; the native guard lives
outside this module. No ranking is used to establish completeness or uniqueness.
"""
from __future__ import annotations
from array import array
from bisect import bisect_left
from collections import defaultdict, Counter
from dataclasses import dataclass
import hashlib,json,struct,sys
from types import MappingProxyType

def require(cond,msg):
    if not cond: raise ValueError(msg)
def canon(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def digest(x):
    return hashlib.sha256(x).hexdigest()

@dataclass(frozen=True,order=True)
class Entity:
    cls:str
    identity:str

@dataclass(frozen=True,order=True)
class Relation:
    name:str
    left_role:str
    right_role:str

@dataclass(frozen=True,order=True)
class Edge:
    world:str
    context:tuple[str,...]
    trajectory:tuple[str,...]
    relation:Relation
    start:Entity
    end:Entity

@dataclass(frozen=True,order=True)
class Query:
    world:str
    context:tuple[str,...]
    trajectory:tuple[str,...]
    start:Entity
    first:Relation
    second:Relation
    end:Entity
    middle:Entity|None=None

def path_edges(q,m):
    return (Edge(q.world,q.context,q.trajectory,q.first,q.start,m),
            Edge(q.world,q.context,q.trajectory,q.second,m,q.end))

def matches(a,b,q):
    # Independent semantic path predicate for validation, not a lookup grant.
    return (a.world==b.world==q.world and a.context==b.context==q.context and
            a.trajectory==b.trajectory==q.trajectory and a.relation==q.first and
            b.relation==q.second and a.start==q.start and b.end==q.end and
            a.end==b.start and (q.middle is None or a.end==q.middle))

def fingerprint(seed,world,i,d,degenerate=False):
    """Three distinct deterministic bits for exact *local* middle ID.

    The same exact identity uses the same mask on the two complementary role
    supports. Independent world salts; no cross-world/trajectory lookup enters
    this function. Sparse OR bundle is conservative, not a semantic embedding.
    """
    if degenerate: return 1
    h=hashlib.sha256(canon((seed,world,i))).digest()
    mask=0
    for j in range(3):
        p=int.from_bytes(h[4*j:4*j+4],'little')%d
        while mask&(1<<p): p=(p+1)%d
        mask|=1<<p
    return mask

def iter_bits(mask):
    while mask:
        lsb=mask&-mask
        yield lsb.bit_length()-1
        mask^=lsb

@dataclass(frozen=True,init=False)
class Support:
    size:int
    n:int
    mode:str
    signature:int
    dense:bool
    data:bytes|int|frozenset
    def __init__(self,ids,n,mode,seed,world,d=0):
        ids=tuple(sorted(set(ids)))
        require(bool(ids) and 0<=ids[0]<=ids[-1]<n,'support bounds')
        dense=mode=='hybrid' and (n+7)//8 < 4*len(ids)
        if dense:
            data=sum(1<<i for i in ids)
        elif mode=='hash':
            data=frozenset(ids)
        else:
            packed=array('I',ids)
            require(packed.itemsize==4,'uint32 support')
            if sys.byteorder!='little':packed.byteswap()
            data=packed.tobytes()
        signature=0
        if mode=='hfilter':
            for i in ids:signature|=fingerprint(seed,world,i,d,d==1)
        for k,v in dict(size=len(ids),n=n,mode=mode,signature=signature,dense=dense,data=data).items():
            object.__setattr__(self,k,v)
    def sparse_view(self):
        # Immutable packed bytes, never share a mutable backing array.
        if sys.byteorder=='little':return memoryview(self.data).cast('I')
        a=array('I');a.frombytes(self.data);a.byteswap();return a
    def members(self):
        if self.dense:return iter_bits(self.data)
        if self.mode=='hash':return iter(sorted(self.data))
        return iter(self.sparse_view())
    def contains(self,i):
        if i<0 or i>=self.n:return False
        if self.dense:return bool(self.data&(1<<i))
        if self.mode=='hash':return i in self.data
        a=self.sparse_view();k=bisect_left(a,i)
        return k<self.size and a[k]==i
    def payload(self):
        if self.dense:return self.data.to_bytes((self.n+7)//8,'little')
        if self.mode!='hash':return self.data
        ids=array('I',self.members())
        if sys.byteorder!='little':ids.byteswap()
        return ids.tobytes()

class Hierarchical:
    """Two sparse directional support buckets per exact observed edge.

    Internal key = (world, ordered context, trajectory, relation name, both
    declared roles, direction, exact outer scoped identity ID). Middle IDs are
    local to a world catalog of (source class, literal identity). The case
    fixture explicitly declares that such IDs are role-invariant across FROM
    and TO; that is not autonomous reference/coreference resolution.
    """
    MODES=('sparse','hash','hybrid','hfilter')
    def __setattr__(self,k,v):
        if getattr(self,'_sealed',False):raise AttributeError('immutable issued candidate index')
        object.__setattr__(self,k,v)
    def __init__(self,edges,mode,seed=0,d=0):
        require(mode in self.MODES and type(seed)is int and (d in (1,8,64,256) if mode=='hfilter' else d==0),'mode/dimension')
        edges=tuple(sorted(set(edges)))
        require(len(edges)<=100000,'bounded detached edge count')
        self.mode=mode;self.seed=seed;self.d=d
        catalog=defaultdict(set)
        for e in edges:
            require(type(e)is Edge,'typed edge identity')
            catalog[e.world].update((e.start,e.end))
        self.catalog=MappingProxyType({w:tuple(sorted(v)) for w,v in sorted(catalog.items())})
        self.lookup=MappingProxyType({w:MappingProxyType({e:i for i,e in enumerate(v)}) for w,v in self.catalog.items()})
        pending=defaultdict(set)
        for e in edges:
            x=self.lookup[e.world][e.start];y=self.lookup[e.world][e.end]
            p=(e.world,e.context,e.trajectory,e.relation)
            pending[(*p,'out',x)].add(y)
            pending[(*p,'in',y)].add(x)
        groups=defaultdict(dict)
        for k,ids in sorted(pending.items()):
            groups[k[:4]][k[4:]]=Support(ids,len(self.catalog[k[0]]),mode,seed,k[0],d)
        self.groups=MappingProxyType({k:MappingProxyType(v) for k,v in sorted(groups.items())})
        self.edge_count=len(edges);self._sealed=True
    def support_items(self):
        for prefix,group in self.groups.items():
            for slot,support in group.items():yield (*prefix,*slot),support
    def support_count(self):return sum(map(len,self.groups.values()))
    def keys(self,q):
        require(type(q)is Query,'typed exact query')
        ids=self.lookup.get(q.world,{})
        x=ids.get(q.start);y=ids.get(q.end)
        return ((*((q.world,q.context,q.trajectory,q.first)),'out',x),
                (*((q.world,q.context,q.trajectory,q.second)),'in',y),ids)
    def query(self,q,stats=None):
        """Return full candidate set. Exact validation required externally."""
        akey,bkey,ids=self.keys(q)
        a=self.groups.get(akey[:4],{}).get(akey[4:]);b=self.groups.get(bkey[:4],{}).get(bkey[4:])
        if stats is not None:stats['queries']+=1
        if a is None or b is None:
            if stats is not None:stats['missing_bucket']+=1
            return ()
        if q.middle is not None:
            i=ids.get(q.middle)
            if stats is not None:stats['explicit_middle']+=1
            if i is None:return ()
            if stats is not None:stats['exact_member_checks']+=2
            return (q.middle,) if a.contains(i) and b.contains(i) else ()
        if self.mode=='hfilter' and not(a.signature&b.signature):
            if stats is not None:
                stats['signature_disjoint']+=1
                stats['potential_members_skipped']+=min(a.size,b.size)
            return ()
        if a.dense and b.dense:
            if stats is not None:
                stats['exact_bitmap_joins']+=1
                stats['potential_members_skipped']+=min(a.size,b.size)
            out=iter_bits(a.data&b.data)
        elif self.mode=='hash':
            if stats is not None:
                stats['hash_join']+=1;stats['exact_member_checks']+=min(a.size,b.size)
            out=iter(sorted(a.data&b.data))
        else:
            if a.size>b.size or (a.dense and not b.dense):a,b=b,a
            def scan():
                for i in a.members():
                    if stats is not None:stats['enumerated_members']+=1
                    if self.mode=='hfilter':
                        if stats is not None:stats['signature_member_checks']+=1
                        z=fingerprint(self.seed,q.world,i,self.d,self.d==1)
                        if (b.signature&z)!=z:
                            if stats is not None:stats['signature_rejected_members']+=1
                            continue
                    if stats is not None:stats['exact_member_checks']+=1
                    if b.contains(i):yield i
                    elif self.mode=='hfilter' and stats is not None:stats['signature_false_positive_members']+=1
            out=scan()
        return tuple(self.catalog[q.world][i] for i in sorted(out))
    def legacy_flat_pack(self):
        """First-pass exact packet, repeated JSON keys; size control only."""
        keys=[];data=bytearray()
        for (world,context,trajectory,relation,direction,outer),s in self.support_items():
            v=s.payload()
            sig=s.signature.to_bytes((self.d+7)//8,'little') if self.mode=='hfilter' else b''
            keys.append([world,context,trajectory,[relation.name,relation.left_role,relation.right_role],direction,outer,s.size,s.dense,len(v),len(sig)])
            data.extend(v);data.extend(sig)
        meta=canon(dict(mode=self.mode,d=self.d,seed=self.seed,edge_count=self.edge_count,
                        catalog={w:[[e.cls,e.identity] for e in ids] for w,ids in self.catalog.items()},keys=keys))
        body=b'P92\0'+struct.pack('<I',len(meta))+meta+data
        return body+hashlib.sha256(body).digest()
    def pack(self):
        """Compact grouped role/context-local detached artifact, no authority."""
        groups=[];data=bytearray()
        for (world,context,trajectory,relation),group in self.groups.items():
            groups.append([world,context,trajectory,[relation.name,relation.left_role,relation.right_role],len(group)])
            for (direction,outer),s in group.items():
                # No repeated context/relation strings and no repeated extent.
                data.extend(struct.pack('<BBII',int(direction=='out'),int(s.dense),outer,s.size))
                data.extend(s.payload())
                if self.mode=='hfilter':data.extend(s.signature.to_bytes((self.d+7)//8,'little'))
        meta=canon(dict(mode=self.mode,d=self.d,seed=self.seed,edge_count=self.edge_count,
                        catalog={w:[[e.cls,e.identity] for e in ids] for w,ids in self.catalog.items()},groups=groups))
        body=b'P92H'+struct.pack('<I',len(meta))+meta+data
        return body+hashlib.sha256(body).digest()
    @classmethod
    def unpack(cls,blob,expected_sha):
        """Decode against externally supplied artifact digest; still detached."""
        require(type(blob)is bytes and 40<=len(blob)<=64*1024*1024 and digest(blob)==expected_sha,'external packet digest')
        require(blob[:4]==b'P92H' and hashlib.sha256(blob[:-32]).digest()==blob[-32:],'packet framing and checksum')
        mlen=struct.unpack('<I',blob[4:8])[0];require(mlen<=len(blob)-40,'metadata size')
        try:meta=json.loads(blob[8:8+mlen])
        except (ValueError,TypeError) as e:raise ValueError('canonical metadata') from e
        data=blob[8+mlen:-32]
        try:
            require(type(meta)is dict and set(meta)=={'mode','d','seed','edge_count','catalog','groups'},'metadata schema')
            require(meta['mode'] in cls.MODES and type(meta['seed'])is int and (meta['d'] in (1,8,64,256) if meta['mode']=='hfilter' else meta['d']==0),'mode/dimension')
            require(type(meta['edge_count'])is int and 0<=meta['edge_count']<=100000,'bounded detached edge count')
            require(type(meta['catalog'])is dict and type(meta['groups'])is list,'catalog/group type')
            cats={w:tuple(Entity(*e) for e in items) for w,items in meta['catalog'].items()}
            require(sum(map(len,cats.values()))<=2*meta['edge_count'] and all(len(v)==len(set(v)) for v in cats.values()),'catalog limits')
            supports=set();prefixes=set();offset=0
            sigbytes=(meta['d']+7)//8 if meta['mode']=='hfilter' else 0
            # Reconstruct both directional edges independently; reject mismatch.
            out=set();rev=set()
            for w,c,t,r,count in meta['groups']:
                r=Relation(*r);prefix=w,tuple(c),tuple(t),r
                require(prefix not in prefixes and w in cats and type(count)is int and 0<count<=2*meta['edge_count'],'group key/count')
                prefixes.add(prefix)
                for _ in range(count):
                    require(offset+10<=len(data),'support header extent')
                    direction,dense,outer,size=struct.unpack('<BBII',data[offset:offset+10]);offset+=10
                    require(direction in (0,1) and dense in (0,1) and type(outer)is int and 0<=outer<len(cats[w]),'support header')
                    require(size>0 and size<=len(cats[w]),'support count range')
                    key=(*prefix,direction,outer);require(key not in supports,'duplicate bucket');supports.add(key)
                    nbytes=(len(cats[w])+7)//8 if dense else 4*size
                    require(offset+nbytes+sigbytes<=len(data),'payload extent')
                    p=data[offset:offset+nbytes];offset+=nbytes+sigbytes
                    if dense:
                        ids=tuple(iter_bits(int.from_bytes(p,'little')))
                    else:
                        a=array('I');a.frombytes(p)
                        if sys.byteorder!='little':a.byteswap()
                        ids=tuple(a)
                    require(len(ids)==size and ids==tuple(sorted(set(ids))) and 0<=ids[0]<=ids[-1]<len(cats[w]),'support canonical/range')
                    for i in ids:
                        a,b=(outer,i) if direction else (i,outer)
                        e=Edge(w,tuple(c),tuple(t),r,cats[w][a],cats[w][b])
                        (out if direction else rev).add(e)
            require(offset==len(data) and out==rev and len(out)==meta['edge_count'],'complete two-direction catalog')
            obj=cls(out,meta['mode'],meta['seed'],meta['d'])
            require(obj.pack()==blob,'canonical restore and signature parity')
        except (TypeError,KeyError,IndexError,struct.error,OverflowError) as e:raise ValueError('malformed detached packet') from e
        return obj
    def accounting(self):
        blob=self.pack()
        metadata=struct.unpack('<I',blob[4:8])[0]
        payload=sum(len(s.payload()) for _,s in self.support_items())
        signature=self.support_count()*((self.d+7)//8) if self.mode=='hfilter' else 0
        headers=10*self.support_count()
        require(len(blob)==40+metadata+headers+payload+signature,'complete storage accounting')
        return dict(total_bytes=len(blob),metadata_bytes=metadata,support_header_bytes=headers,support_bytes=payload,signature_bytes=signature,
                    framing_checksum_bytes=40,legacy_flat_total_bytes=len(self.legacy_flat_pack()),edges=self.edge_count,buckets=self.support_count(),groups=len(self.groups),
                    entities=sum(map(len,self.catalog.values())),dense_buckets=sum(s.dense for _,s in self.support_items()))

def deep_size(x,seen=None):
    """Approximate resident Python graph incl object headers, shared refs once.
    Does not count interpreter/library global code, native torch or allocator RSS.
    """
    if seen is None:seen=set()
    if id(x) in seen:return 0
    seen.add(id(x));n=sys.getsizeof(x)
    if isinstance(x,MappingProxyType):return n+sys.getsizeof(dict(x))+sum(deep_size(k,seen)+deep_size(v,seen) for k,v in x.items())
    if isinstance(x,dict):return n+sum(deep_size(k,seen)+deep_size(v,seen) for k,v in x.items())
    if isinstance(x,(tuple,list,set,frozenset)):return n+sum(deep_size(v,seen) for v in x)
    if hasattr(x,'__dict__'):return n+deep_size(vars(x),seen)
    return n

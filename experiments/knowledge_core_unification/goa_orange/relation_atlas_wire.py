"""Canonical cold numerical atlas capsule. Digest integrity, not authority.
Restored sums are numerical snapshots, not independently verified facts or
current HKB proofs. Exact source/group identifiers retained in manifest.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import struct
import numpy as np
from .factorized_relation_atlas import HybridMaskedAtlas,DenseAtlas,ExemplarAtlas,ObservedEndpoint,_int_bytes,_exp
from .relation_availability import MutableDenseRelationAtlas

MAGIC=b'GOAREL37'
HEADER=struct.Struct('<8sBHHHHIH') # kind,d,min,A,C,evidence,count

@dataclass(frozen=True)
class NumericCapsule:
    wire:bytes
    sha:str
    manifest_bytes:int
    payload_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _manifest(model,kind,count):
    A,C,d=len(model.actors),len(model.contexts),model.d;E=len(model.evidence)
    if not 1<=A<=512 or not 1<=C<=512 or not 1<=d<=128 or not 1<=model.min_groups<=65535 or not 0<=count<=65535 or not 1<=E<=A*C:raise ValueError('bounded atlas wire inventory')
    z=bytearray(HEADER.pack(MAGIC,kind,d,model.min_groups,A,C,E,count))
    for u in model.actors:z.extend(struct.pack('<q',u))
    for c in model.contexts:
        b=c.encode('utf-8')
        if not 1<=len(b)<=1024:raise ValueError('bounded context string')
        z.extend(struct.pack('<H',len(b)));z.extend(b)
    for (u,c),dig in sorted(model.evidence.items()):
        z.extend(struct.pack('<HH',model.actor_index[u],model.context_index[c]))
        for a in dig:z.extend(bytes.fromhex(a))
    return bytes(z)

def _hybrid_payload(model):
    z=bytearray(np.asarray(model.exponents,dtype='<u2').tobytes())
    for k,m in sorted(model.classes.items()):
        z.extend(k.to_bytes(model.context_mask_bytes,'little'));z.extend(m.to_bytes(model.actor_mask_bytes,'little'));kind=model.class_kind[k];z.append(0 if kind=='sum'else 1)
        contexts=[c for i,c in enumerate(model.contexts)if (k>>i)&1]
        if kind=='sum':
            sums=[model.sums[k,c]for c in contexts];widths=tuple(max(_int_bytes(v[j])for v in sums)for j in range(model.d));z.extend(np.asarray(widths,dtype='<u2').tobytes())
            for v in sums:
                for x,w in zip(v,widths,strict=True):z.extend(int(x).to_bytes(w,'little',signed=True))
        elif kind=='raw':
            for u in model.actors_for(m):
                for c in contexts:z.extend(np.asarray(model.raw[u,c],dtype='<f8').tobytes())
        else:raise ValueError('invalid class kind')
    return bytes(z)

def _dense_payload(model):
    z=bytearray()
    for (a,b),(v,m) in sorted(model.table.items()):
        z.extend(struct.pack('<HH',model.context_index[a],model.context_index[b]));z.extend(int(m).to_bytes(model.actor_mask_bytes,'little'));z.extend(np.asarray(v,dtype='<f8').tobytes())
    return bytes(z)

def _mutable_dense_payload(model):
    widths=model.widths;z=bytearray(np.asarray(model.exponents,dtype='<u2').tobytes()+np.asarray(widths,dtype='<u2').tobytes())
    for (a,b),(v,m) in sorted(model.table.items()):
        z.extend(struct.pack('<HH',model.context_index[a],model.context_index[b]));z.extend(int(m).to_bytes(model.actor_mask_bytes,'little'))
        for x,w in zip(v,widths,strict=True):z.extend(int(x).to_bytes(w,'little',signed=True))
    return bytes(z)

def _exemplar_payload(model):
    z=bytearray(np.asarray(model.exponents,dtype='<u2').tobytes())
    for k in sorted(model.evidence):z.extend(np.asarray(model.values[k],dtype='<f8').tobytes())
    return bytes(z)

def pack_numeric_atlas(model):
    if type(model)is HybridMaskedAtlas:
        manifest=_manifest(model,0,len(model.classes));payload=_hybrid_payload(model)
    elif type(model)is DenseAtlas:
        manifest=_manifest(model,1,len(model.table));payload=_dense_payload(model)
    elif type(model)is MutableDenseRelationAtlas:
        manifest=_manifest(model,2,len(model.table));payload=_mutable_dense_payload(model)
    elif type(model)is ExemplarAtlas:
        manifest=_manifest(model,3,0);payload=_exemplar_payload(model)
    else:raise ValueError('explicit supported numerical representation')
    if len(payload)!=model.model_bytes:raise ArithmeticError('wire/model payload mismatch')
    wire=manifest+payload
    if len(wire)>32*1024*1024:raise ValueError('bounded wire size')
    return NumericCapsule(wire,sha256(wire).hexdigest(),len(manifest),len(payload))

class _Reader:
    def __init__(self,w):self.w=w;self.i=0
    def read(self,n):
        if type(n)is not int or n<0 or self.i+n>len(self.w):raise ValueError('truncated atlas capsule')
        v=self.w[self.i:self.i+n];self.i+=n;return v
    def uint(self,n):return int.from_bytes(self.read(n),'little')
    def array(self,dtype,n):return np.frombuffer(self.read(np.dtype(dtype).itemsize*n),dtype=dtype)

def restore_numeric_atlas(wire,expected_sha):
    if type(wire)is not bytes or len(wire)>32*1024*1024 or type(expected_sha)is not str or sha256(wire).hexdigest()!=expected_sha:raise ValueError('explicit expected numerical capsule SHA')
    r=_Reader(wire);magic,kind,d,mg,A,C,E,count=HEADER.unpack(r.read(HEADER.size))
    if magic!=MAGIC or kind not in (0,1,2,3)or not 1<=d<=128 or not 1<=A<=512 or not 1<=C<=512 or not 1<=mg<=65535 or not 1<=E<=A*C:raise ValueError('canonical capsule header')
    actors=tuple(struct.unpack('<q',r.read(8))[0]for _ in range(A));contexts=[]
    for _ in range(C):
        n=r.uint(2)
        if not 1<=n<=1024:raise ValueError('bounded context')
        contexts.append(r.read(n).decode('utf-8'))
    contexts=tuple(contexts)
    if tuple(sorted(set(actors)))!=actors or tuple(sorted(set(contexts)))!=contexts:raise ValueError('canonical actor/context order')
    model=object.__new__((HybridMaskedAtlas,DenseAtlas,MutableDenseRelationAtlas,ExemplarAtlas)[kind])
    model.actors=actors;model.contexts=contexts;model.d=d;model.min_groups=mg;model.actor_index={u:i for i,u in enumerate(actors)};model.context_index={c:i for i,c in enumerate(contexts)};model.actor_mask_bytes=(A+7)//8;model.context_mask_bytes=(C+7)//8;model.evidence={};model.actor_context_masks={u:0 for u in actors};model.context_actor_masks={c:0 for c in contexts}
    prev=(-1,-1)
    for _ in range(E):
        i,j=struct.unpack('<HH',r.read(4))
        if i>=A or j>=C or (i,j)<=prev:raise ValueError('canonical distinct evidence')
        prev=(i,j);u,c=actors[i],contexts[j];model.evidence[u,c]=tuple(r.read(32).hex()for _ in range(3));model.actor_context_masks[u]|=1<<j;model.context_actor_masks[c]|=1<<i
    if not all(model.actor_context_masks.values())or not all(model.context_actor_masks.values()):raise ValueError('empty canonical inventory')
    if kind==0:
        model.exponents=tuple(map(int,r.array('<u2',d)));model.classes={};model.class_kind={};model.sums={};model.raw={}
        if any(e>1074 for e in model.exponents)or not 1<=count<=A:raise ValueError('bounded classes or scale')
        expect={}
        for u,k in model.actor_context_masks.items():expect[k]=expect.get(k,0)|(1<<model.actor_index[u])
        for _ in range(count):
            k=r.uint(model.context_mask_bytes);m=r.uint(model.actor_mask_bytes);typ=r.uint(1)
            if k in model.classes or expect.get(k)!=m or typ not in (0,1):raise ValueError('exact mask class inventory')
            model.classes[k]=m;model.class_kind[k]='sum'if typ==0 else'raw';cs=[c for i,c in enumerate(contexts)if (k>>i)&1]
            if typ==0:
                widths=tuple(map(int,r.array('<u2',d)))
                if any(not 1<=w<=256 for w in widths):raise ValueError('bounded signed sum width')
                for c in cs:model.sums[k,c]=[int.from_bytes(r.read(w),'little',signed=True)for w in widths]
            else:
                for u in model.actors_for(m):
                    for c in cs:
                        co=tuple(map(float,r.array('<f8',d)));source,target,binding=model.evidence[u,c]
                        if ObservedEndpoint(u,c,source,target,co).binding_sha!=binding:raise ValueError('raw exemplar binding mismatch')
                        model.raw[u,c]=co
        if model.classes!=expect:raise ValueError('incomplete class inventory')
    elif kind==1:
        model.table={};prev=(-1,-1)
        for _ in range(count):
            i,j=struct.unpack('<HH',r.read(4));m=r.uint(model.actor_mask_bytes);v=tuple(map(float,r.array('<f8',d)))
            if i>=j or j>=C or (i,j)<=prev or m!=(model.context_actor_masks[contexts[i]]&model.context_actor_masks[contexts[j]])or m.bit_count()<mg or not np.isfinite(v).all():raise ValueError('canonical dense relation mask')
            prev=(i,j);model.table[contexts[i],contexts[j]]=(v,m)
        model.model_bytes=count*(d*8+model.actor_mask_bytes+4)
    elif kind==2:
        model.exponents=tuple(map(int,r.array('<u2',d)));widths=tuple(map(int,r.array('<u2',d)));model.table={};prev=(-1,-1)
        if any(e>1074 for e in model.exponents)or any(not 1<=w<=256 for w in widths):raise ValueError('bounded exact dense scale')
        for _ in range(count):
            i,j=struct.unpack('<HH',r.read(4));m=r.uint(model.actor_mask_bytes);v=[int.from_bytes(r.read(w),'little',signed=True)for w in widths]
            if i>=j or j>=C or (i,j)<=prev or not m or m!=(model.context_actor_masks[contexts[i]]&model.context_actor_masks[contexts[j]]):raise ValueError('canonical mutable dense relation mask')
            prev=(i,j);model.table[contexts[i],contexts[j]]=(v,m)
        expected={(a,b):model.context_actor_masks[a]&model.context_actor_masks[b]for i,a in enumerate(contexts)for b in contexts[i+1:]if model.context_actor_masks[a]&model.context_actor_masks[b]}
        if {k:m for k,(v,m)in model.table.items()}!=expected:raise ValueError('incomplete mutable pair inventory')
    else:
        if count!=0:raise ValueError('canonical exemplar count')
        model.exponents=tuple(map(int,r.array('<u2',d)));model.values={}
        if any(e>1074 for e in model.exponents):raise ValueError('bounded exemplar scale')
        for (u,c),(source,target,binding) in sorted(model.evidence.items()):
            v=tuple(map(float,r.array('<f8',d)))
            if ObservedEndpoint(u,c,source,target,v).binding_sha!=binding or any(_exp(x)>e for x,e in zip(v,model.exponents,strict=True)):raise ValueError('exemplar binding/scale mismatch')
            model.values[u,c]=v
    if r.i!=len(wire)or pack_numeric_atlas(model).wire!=wire:raise ValueError('noncanonical capsule payload')
    return model

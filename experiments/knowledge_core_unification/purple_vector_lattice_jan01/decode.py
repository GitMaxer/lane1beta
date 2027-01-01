"""One exact issued M: vectorized signed lattice words and integer simplex.
No content retained and no source recovery substitute. Legacy/incompatible
or non-grid template takes explicit ordinary decode, source checked as usual.
"""
from time import perf_counter_ns
import zlib
import numpy as np
from ..hkb.contract import require
from ..hkb.lattice import Field
from ..hkb.superposition import TOL
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_shared_basis_jan01.codec import Page,LATTICE,BASE,canonical,shape

def words(payload,n):
    require(type(payload)is bytes and 2<=len(payload)and type(n)is int and 1<=n<=512,'bounded lattice payload')
    size,mode=payload[:2];require(1<=size<=8 and mode in(0,1),'exact lattice word header');raw=payload[2:]
    if mode:
        z=zlib.decompressobj();raw=z.decompress(raw,n*size+1);require(z.eof and not z.unused_data and not z.unconsumed_tail and len(raw)==n*size,'exact lattice zipped bytes');b=np.frombuffer(raw,np.uint8).reshape(size,n).T
    else:
        require(len(raw)==n*size,'exact lattice word length');b=np.frombuffer(raw,np.uint8).reshape(n,size)
    # Sign-extend every little-endian word into a full 8-byte lane.
    # No signed shifts or overflow; portable endian conversion explicit.
    pad=np.empty((n,8),dtype=np.uint8);pad[:]=np.where((b[:,-1]&128)!=0,255,0).astype(np.uint8)[:,None];pad[:,:size]=b
    return np.ascontiguousarray(pad.view('<i8').reshape(n),dtype=np.int64)
def exact_grid(p):
    p=np.asarray(p,dtype=float);require(p.shape==(3,)and np.isfinite(p).all(),'exact template triangle');v=p*Q;r=np.rint(v);require(np.array_equal(v,r)and np.min(r)>=0 and np.max(r)<=Q and r.sum()==Q,'full canonical dyadic grid template');return r.astype(np.int64)
def work_bound(page,policy):
    n=sum(s.mask.bit_count()for s in page.slots);return 65536+max(1,n)*512+max(page.width,2*n)*64+len(page.payload)*4

def decode(page,policy,d,cache,stats):
    t=perf_counter_ns()
    require(type(page)is Page and page.valid(policy,d)and policy.lattice_bits==40 and policy.carrier in('geo','flat'),'exact issued vector lattice page')
    ids,levels,bits=page.metadata(policy);n=sum(bits);total=len(ids);require(len(levels)==len(bits)==total and 0<total<=policy.max_facets and total<=256,'bounded exact metadata');base=np.full((128,3),-Q,dtype=np.int64);base[0]=exact_grid(canonical(BASE,policy))
    for i,p in d:base[i]=exact_grid(p)
    stat=perf_counter_ns();vectors=base[np.frombuffer(ids,np.uint8)].copy();require(np.all(vectors>=0)and np.all(vectors.sum(axis=1)==Q),'unknown/noncanonical dictionary entry');stats['vector_template_ns']+=perf_counter_ns()-stat
    if n:
        require(page.mode==LATTICE,'incompatible nonlattice active payload');geo=policy.carrier=='geo';size=page.width if geo else 2*n;require(1<=size<=512,'bounded integer payload lane count');stat=perf_counter_ns();y=words(page.payload,size);limit=(2*n*Q if geo else Q);require(np.all(y>=-limit)and np.all(y<=limit),'exact lattice word range');stats['vector_words_ns']+=perf_counter_ns()-stat
        if geo:
            stat=perf_counter_ns();ss=shape(page.slots,bits);require(2*n<=page.width,'exact geometry rank envelope');a,inv,cond=cache.get(ss,page.width,policy.seed);raw=y.astype(float)/(np.sqrt(page.width)*Q);r=inv@raw;require(np.asarray(r).shape==(2*n,)and np.isfinite(r).all()and np.max(np.abs(a@r-raw))<=TOL,'same independent geometric reconstruction');r0=np.asarray(r)*Q;z=np.rint(r0);require(np.array_equal(r0,z)and np.all(z>=-Q)and np.all(z<=Q),'exact residual grid');res=z.astype(np.int64).reshape(-1,2);stats['vector_geometry_ns']+=perf_counter_ns()-stat
        else:res=y.reshape(-1,2)
        stat=perf_counter_ns();ix=np.flatnonzero(bits);require(len(ix)==n==len(res),'exact active facet count');vectors[ix,:2]+=res;vectors[ix,2]-=res.sum(axis=1);stats['vector_add_ns']+=perf_counter_ns()-stat
    stat=perf_counter_ns();require(np.all(vectors>=0)and np.all(vectors<=Q)and np.all(vectors.sum(axis=1)==Q),'exact integer simplex outside canonical grid');out={};j=0
    for s in page.slots:
        rows=[]
        for i in s.indices():
            a,b,c=map(int,vectors[j]);rows.append((i,levels[j],(a/Q,b/Q,c/Q)));j+=1
        out[s.key]=Field(tuple(rows))
    require(j==total and len(out)==len(page.slots),'exact output facet count');stats['vector_rebuild_ns']+=perf_counter_ns()-stat;stats['vector_exact_pages']+=1;stats['vector_decode_ns']+=perf_counter_ns()-t;return out

def checked(page,policy,d,cache,stats,mode='vector'):
    require(mode in('vector','ordinary'),'explicit detached decoder mode')
    if mode=='ordinary':
        t=perf_counter_ns();out=page.decode(policy,d,cache);stats['ordinary_decode_ns']+=perf_counter_ns()-t;stats['ordinary_pages']+=1;return out
    try:return decode(page,policy,d,cache,stats)
    except (ValueError,TypeError,AttributeError,OverflowError,KeyError,IndexError,np.linalg.LinAlgError,zlib.error):
        stats['vector_refused']+=1;t=perf_counter_ns();out=page.decode(policy,d,cache);stats['vector_fallback_ns']+=perf_counter_ns()-t;stats['vector_fallback_pages']+=1;return out

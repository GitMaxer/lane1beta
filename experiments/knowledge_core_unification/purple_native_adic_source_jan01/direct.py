"""Current authenticated packet -> exact y -> numeric field candidate.
Original Page byte reconstruction mandatory admission/restore, not repeated
for successful authenticated current direct read; same source proof outside.
"""
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..hkb.lattice import Field
from ..hkb.superposition import TOL
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_shared_basis_jan01.codec import LATTICE,BASE,canonical,shape
from ..purple_vector_lattice_jan01.decode import exact_grid
from ..purple_geometric_bitplanes_jan01 import bitpack,parity
from ..purple_direct_transport_jan01 import bitset
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_native_adic_compile_jan01 import kernel

def decoded_words(p,policy,mode,basis_cache,stats):
    require(p.mode==LATTICE and policy.lattice_bits==40 and p.kind in('generic','outer3','adic8')and mode in('dense','bitset','cached'),'explicit authenticated compressed lattice')
    n=sum(p.metadata(policy)[2]);geo=policy.carrier=='geo';size=p.width if geo else 2*n
    if p.kind=='generic':y=bitpack.unpack(p.packet)
    elif p.kind=='adic8':
        require(geo and p.packet[3]==8,'canonical fixed modular carrier');y=kernel.decode(p.envelope().layout(policy),p.packet,basis_cache,stats) if basis_cache is not None else basis.decode(p.envelope().layout(policy),p.packet,None)
    else:
        require(geo and p.packet[3]==3,'canonical geometric compressed carrier');l=p.envelope().layout(policy);y=bitset.decode_outer(l,p.packet)if mode in('bitset','cached')else parity.decode_outer(l,p.packet)
    lim=2*n*Q if geo else Q;require(type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(size,)and np.all(y>=-lim)and np.all(y<=lim),'exact decoded spectrum range');return y

def decode(p,policy,d,cache,stats,mode,basis_cache=None):
    t=perf_counter_ns();require(p.valid(policy,d),'current authenticated transport packet metadata');s=perf_counter_ns();y=decoded_words(p,policy,mode,basis_cache,stats);stats['direct_words_ns']+=perf_counter_ns()-s;require(p.proof_pin==p.commit_spectrum(y),'authenticated canonical exact spectrum digest mismatch');stats['direct_digest_verified']+=1
    ids,levels,bits=p.metadata(policy);n=sum(bits);total=len(ids);require(len(levels)==len(bits)==total and 0<total<=policy.max_facets and n>0,'exact current metadata')
    base=np.full((128,3),-Q,dtype=np.int64);base[0]=exact_grid(canonical(BASE,policy))
    for i,q in d:base[i]=exact_grid(q)
    vectors=base[np.frombuffer(ids,np.uint8)].copy();require(np.all(vectors>=0)and np.all(vectors.sum(axis=1)==Q),'exact canonical template')
    if policy.carrier=='geo':
        s=perf_counter_ns();ss=shape(p.slots,bits);require(2*n<=p.width,'exact geometry rank envelope');a,inv,cond=cache.get(ss,p.width,policy.seed);raw=y.astype(float)/(np.sqrt(p.width)*Q);r=inv@raw;require(np.asarray(r).shape==(2*n,)and np.isfinite(r).all()and np.max(np.abs(a@r-raw))<=TOL,'same independent geometric reconstruction');r0=np.asarray(r)*Q;z=np.rint(r0);require(np.array_equal(r0,z)and np.all(z>=-Q)and np.all(z<=Q),'exact residual grid');res=z.astype(np.int64).reshape(-1,2);stats['direct_geometry_ns']+=perf_counter_ns()-s
    else:res=y.reshape(-1,2)
    ix=np.flatnonzero(bits);require(len(ix)==n==len(res),'exact active facet count');vectors[ix,:2]+=res;vectors[ix,2]-=res.sum(axis=1);require(np.all(vectors>=0)and np.all(vectors<=Q)and np.all(vectors.sum(axis=1)==Q),'exact integer simplex')
    out={};j=0
    for slot in p.slots:
        rows=[]
        for i in slot.indices():
            a,b,c=map(int,vectors[j]);rows.append((i,levels[j],(a/Q,b/Q,c/Q)));j+=1
        out[slot.key]=Field(tuple(rows))
    require(j==total and len(out)==len(p.slots),'exact output facet count');stats['direct_exact_pages']+=1;stats['direct_decode_ns']+=perf_counter_ns()-t;return out

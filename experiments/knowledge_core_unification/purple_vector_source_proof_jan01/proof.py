"""Conservative exact source canonical field comparison, no authority change.
All source receipts, Slot descriptor, directory and original tolerance checks.
"""
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..hkb.lattice import Field
from ..hkb.superposition import Slot,_probe,TOL
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import descriptor,lookup
from ..purple_shared_basis_jan01.gate import Issued,match
from ..purple_shared_basis_jan01.codec import canonical
Q=1<<40
# Coarse guard far exceeds float64 sum/division error scaled by 2^40.
# The explicit outward interval additionally accounts for every possible
# three-term sum ordering and round-to-nearest division.
BOUNDARY=1/64
WORK=65536

def canonical_rows(rows,policy,stats):
    require(type(rows)is tuple and 0<=len(rows)<=64 and policy.lattice_bits==40,'bounded exact source rows')
    if not rows:return ()
    t=perf_counter_ns();p=np.asarray([r[2]for r in rows],dtype=float);require(p.shape==(len(rows),3),'source field shape')
    # Valid Field already has coordinates in [0,1] and sum ~1. For any
    # exceptional row do exactly original scalar canonical, never guess.
    valid=np.isfinite(p).all(axis=1)&(p>=0).all(axis=1)&(p<=1).all(axis=1)
    a,b,c=p.T;s0=(a+b)+c;s1=a+(b+c);s2=(a+c)+b;sl=np.minimum(np.minimum(s0,s1),s2);sh=np.maximum(np.maximum(s0,s1),s2);valid&=(np.abs(sl-1)<TOL/2)&(np.abs(sh-1)<TOL/2)&(sl>0)
    # Any zero/invalid denominator is routed scalar. The outer nextafter
    # encloses sum RN in all permutations and division RN. Multiplying by
    # exact power of two does not round normal binary values; outward
    # nextafter after multiply additionally guards subnormal boundary.
    lo=np.where(valid,np.nextafter(sl,-np.inf),1.);hi=np.where(valid,np.nextafter(sh,np.inf),1.);d=np.where(valid,s0,1.)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        center=p[:,:2]/d[:,None]*Q
        lower=np.nextafter(np.nextafter(p[:,:2]/hi[:,None],-np.inf)*Q,-np.inf)
        upper=np.nextafter(np.nextafter(p[:,:2]/lo[:,None],np.inf)*Q,np.inf)
        r=np.rint(center);l=np.rint(lower);u=np.rint(upper);frac=center-np.floor(center)
    safe=valid&(np.isfinite(center).all(axis=1))&(l==u).all(axis=1)&(r==l).all(axis=1)&(r>=0).all(axis=1)&(r<=Q).all(axis=1)&(np.abs(frac-.5)>BOUNDARY).all(axis=1)
    result=[]
    for j,(i,lev,v)in enumerate(rows):
        if safe[j]:
            aa,bb=map(int,r[j]);bb=min(bb,Q-aa);z=(aa/Q,bb/Q,(Q-aa-bb)/Q);stats['proof_vector_rows']+=1
        else:z=canonical(v,policy);stats['proof_scalar_rows']+=1
        result.append((i,lev,z))
    stats['proof_canonical_ns']+=perf_counter_ns()-t;return tuple(result)
def match_vector(field,source,policy,stats):
    require(type(field)is Field and type(source)is Field and policy.lattice_bits==40,'exact lattice field/source type')
    # Original _same_field performs exact facet/ordinal and raw source
    # tolerance check; numeric authority is exact canonical tuple equality.
    if not _same_field(field,source):return False
    return field.rows==canonical_rows(source.rows,policy,stats)
def proof(x,s,f,stats,mode='vector'):
    require(mode in('vector','ordinary')and type(x)is Issued,'explicit exact source proof mode')
    fact=factual(x.memory.owner,_probe(s.key))
    require(fact.evidence.status=='observed'and fact.paired.rows and Slot.from_facts(s.key,fact)==s and descriptor(s)==lookup(x.root,s.key),'source pin mismatch')
    ok=match_vector(f,fact.paired,x.memory.policy,stats)if mode=='vector'else match(f,fact.paired,x.memory.policy)
    require(ok,'source numeric mismatch');return fact

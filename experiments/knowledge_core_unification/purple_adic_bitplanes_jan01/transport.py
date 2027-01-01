"""Detached exact Page reconstruction using authenticated W44 envelope."""
import numpy as np
from ..hkb.contract import require
from ..purple_shared_basis_jan01.codec import Page,LATTICE,lattice_pack
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_vector_lattice_jan01.decode import words
from ..purple_geometric_bitplanes_jan01.transport import candidates as ordinary
from . import adic
def restore(e,p,policy,d):
    require(policy.carrier=='geo'and e.mode==LATTICE,'exact geometric lattice mode')
    y=adic.decode(e.layout(policy),p);n=e.lattice(policy);lim=2*n*Q;require(y.shape==(e.width,)and np.all(y>=-lim)and np.all(y<=lim),'exact original lattice bounds')
    scale=np.sqrt(e.width);payload=lattice_pack(y.astype(float)/(scale*Q),scale,40);require(payload is not None and len(payload)==e.payload_bytes,'original canonical lattice bytes')
    out=Page(e.slots,e.width,e.mode,e.meta,payload,e.seal);require(out.valid(policy,d),'original authenticated Page seal');return out
def candidates(p,policy,d):
    e,out,meta,times=ordinary(p,policy,d)
    if p.mode==LATTICE and policy.carrier=='geo':
        a,m=adic.candidates(e.layout(policy),words(p.payload,p.width))
        for k,v in a.items():
            label='adic'+str(k);meta[label]=m[k];times[label]=int((m[k]['basis_ms']+m[k]['quotient_ms'])*1e6)
            try:require(restore(e,v,policy,d)==p,'byte-identical original Page')
            except (ValueError,TypeError,AttributeError,IndexError,OverflowError):meta[label]['refused']='original exact Page reconstruction refused';continue
            out[label]=v
    return e,out,meta,times

"""Explicit native plan compilation + native candidate residue.
Strict current spectrum and source field proof remain independently Python.
"""
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_geometric_bitplanes_jan01.bitpack import unpack,MAX
from ..purple_native_adic_plan_jan01 import kernel as decoder
from . import cache,compiler
WORK=decoder.WORK
def status():return dict(compiler=compiler.status(),decoder=decoder.status())
def decode(l,p,geometry_cache,stats):
    require(type(geometry_cache)is basis.Cache and type(p)is bytes and 6<len(p)<=131072 and p[:3]==adic.MAGIC and p[3]==8,'fixed authenticated exact modular packet')
    k=8;n=int.from_bytes(p[4:6],'little');require(n<=(l.r*k+7)//8 and 6+n<len(p),'bounded image descriptor header')
    t=perf_counter_ns();plan=cache.get(geometry_cache,l,k);stats['native_plan_ns']+=perf_counter_ns()-t
    try:z=decoder.decode_residue(plan,l,p[6:6+n],stats)
    except (ValueError,TypeError,AttributeError,OverflowError,OSError):
        stats['native_candidate_fallback']+=1;z=basis.decode_residue(plan,l,p[6:6+n])
    q=unpack(p[6+n:]);div=512
    require(q.shape==(l.width,)and np.all(q>=-(MAX//2//div))and np.all(q<=MAX//2//div),'bounded quotient spectrum')
    y=q*div+2*z;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum range')
    return y

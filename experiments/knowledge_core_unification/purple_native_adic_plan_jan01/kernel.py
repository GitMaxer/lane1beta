"""Explicit caller-owned portable C candidate; no automatic native activation."""
import ctypes,os
from time import perf_counter_ns
from functools import lru_cache
import numpy as np
from ..hkb.contract import require
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_geometric_bitplanes_jan01.bitpack import unpack,MAX
LIB_ENV='PURPLE_ADIC_PLAN_LIB'
WORK=4096 # C stack 2x8x8 u64 + caller rank/output/ABI, conservative, excluding Python plan bytes.
@lru_cache(maxsize=1)
def _load(path):
    require(type(path)is str and path,'explicit trusted native modular candidate path')
    t=perf_counter_ns();lib=ctypes.CDLL(path);f=lib.purple_adic_plan_decode
    f.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint16),ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint,ctypes.c_uint)
    f.restype=ctypes.c_int
    return lib,f,perf_counter_ns()-t
def status():
    path=os.environ.get(LIB_ENV)
    if not path:return dict(available=False,reason='explicit library not supplied')
    try:lib,f,ns=_load(path);return dict(available=True,cold_load_ns=ns,stack_and_abi_bound=WORK)
    except (ValueError,OSError,AttributeError)as exc:return dict(available=False,reason=type(exc).__name__)
def decode_residue(plan,l,descriptor,stats=None):
    if stats is None:stats={}
    t=perf_counter_ns()
    require(type(plan)is basis.Plan and plan.k==8 and plan.intact(l,8),'independent current geometry plan pin before native candidate')
    require(type(descriptor)is bytes and len(descriptor)==(sum(plan.ranks)+7)//8 and int.from_bytes(descriptor,'little')>>sum(plan.ranks)==0,'canonical complete modular descriptor')
    path=os.environ.get(LIB_ENV);require(path,'explicit portable native backend requested');lib,f,load_ns=_load(path)
    stats['native_validate_ns']=stats.get('native_validate_ns',0)+perf_counter_ns()-t
    t=perf_counter_ns();out=np.empty(l.width,dtype=np.uint8);ranks=(ctypes.c_uint16*8)(*plan.ranks)
    raw=ctypes.c_char_p(plan.raw);desc=ctypes.c_char_p(descriptor);ptr=ctypes.c_void_p(out.ctypes.data)
    stats['native_marshal_ns']=stats.get('native_marshal_ns',0)+perf_counter_ns()-t
    t=perf_counter_ns();code=f(raw,len(plan.raw),ranks,8,desc,len(descriptor),ptr,len(out),l.width,8);stats['native_kernel_ns']=stats.get('native_kernel_ns',0)+perf_counter_ns()-t;require(code==0,'native modular shape/descriptor refused')
    t=perf_counter_ns();z=out.astype(np.int64);stats['native_copy_ns']=stats.get('native_copy_ns',0)+perf_counter_ns()-t;stats['native_residue_calls']=stats.get('native_residue_calls',0)+1
    return z
def decode(l,p,cache,stats):
    require(type(cache)is basis.Cache and type(p)is bytes and 6<len(p)<=131072 and p[:3]==adic.MAGIC and p[3]==8,'fixed authenticated exact modular packet')
    k=8;n=int.from_bytes(p[4:6],'little');require(n<=(l.r*k+7)//8 and 6+n<len(p),'bounded image descriptor header')
    t=perf_counter_ns();plan=cache.get(l,k);stats['native_plan_ns']=stats.get('native_plan_ns',0)+perf_counter_ns()-t
    try:z=decode_residue(plan,l,p[6:6+n],stats)
    except (ValueError,TypeError,AttributeError,OverflowError,OSError):
        stats['native_candidate_fallback']+=1;z=basis.decode_residue(plan,l,p[6:6+n])
    q=unpack(p[6+n:]);div=512
    require(q.shape==(l.width,)and np.all(q>=-(MAX//2//div))and np.all(q<=MAX//2//div),'bounded quotient spectrum')
    y=q*div+2*z;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum range')
    return y

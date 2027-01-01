"""Portable exact candidate compiler, explicit caller-owned bounded buffers."""
import ctypes,os
from functools import lru_cache
from time import perf_counter_ns
from collections import Counter
import numpy as np
from ..hkb.contract import require
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
LIB_ENV='PURPLE_ADIC_COMPILE_LIB'
STACK_BOUND=8192
MAX_PLAN=1179648
MAX_WORDS=77824
@lru_cache(maxsize=1)
def _load(path):
    require(type(path)is str and path,'explicit trusted native compiler path')
    t=perf_counter_ns();lib=ctypes.CDLL(path);f=lib.purple_adic_plan_compile
    f.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint16),ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t),ctypes.c_uint,ctypes.c_uint,ctypes.c_uint)
    f.restype=ctypes.c_int
    return lib,f,perf_counter_ns()-t
def status():
    path=os.environ.get(LIB_ENV)
    if not path:return dict(available=False,reason='explicit library not supplied')
    try:lib,f,ns=_load(path);return dict(available=True,cold_load_ns=ns,stack_bound=STACK_BOUND,maximum_workspace_words=MAX_WORDS,maximum_plan_bytes=MAX_PLAN)
    except (ValueError,OSError,AttributeError)as exc:return dict(available=False,reason=type(exc).__name__)
def sizes(width,cols):
    require(type(width)is int and width in(256,512)and type(cols)is int and 0<cols<=width,'bounded exact modular generator shape')
    nw=width//64;nb=width//8;gn=cols*8*nw;pn=width*nw;dn=cols*nw;need=2*gn+2*pn+dn;maxraw=cols*36*nb
    require(need<=MAX_WORDS and maxraw<=MAX_PLAN,'bounded compiler buffers');return cols*8*nb,need,maxraw
def compile_raw(g,width,stats=None):
    if stats is None:stats=Counter()
    require(type(g)is list and g and all(type(col)is tuple and len(col)==8 for col in g),'exact canonical generator bitplanes')
    c=len(g);input_len,nwords,maxraw=sizes(width,c);mask=(1<<width)-1
    t=perf_counter_ns();require(all(type(v)is int and 0<=v<=mask for col in g for v in col),'bounded exact generator plane')
    raw=b''.join(v.to_bytes(width//8,'little')for col in g for v in col);require(len(raw)==input_len,'canonical input byte length')
    path=os.environ.get(LIB_ENV);require(path,'explicit native compiler requested');lib,f,load_ns=_load(path)
    out=np.empty(maxraw,dtype=np.uint8);work=np.empty(nwords,dtype=np.uint64);ranks=(ctypes.c_uint16*8)();written=ctypes.c_size_t(0)
    a=ctypes.c_char_p(raw);b=ctypes.c_void_p(out.ctypes.data);w=ctypes.c_void_p(work.ctypes.data)
    stats['compile_marshal_ns']+=perf_counter_ns()-t;stats['compile_buffer_peak']=max(stats['compile_buffer_peak'],input_len+maxraw+nwords*8+STACK_BOUND)
    t=perf_counter_ns();code=f(a,len(raw),b,maxraw,ranks,8,w,nwords,ctypes.byref(written),width,8,c);stats['compile_kernel_ns']+=perf_counter_ns()-t
    require(code==0 and 0<=written.value<=maxraw,'exact native modular compile refused')
    t=perf_counter_ns();rr=tuple(map(int,ranks));require(all(0<=r<=c for r in rr)and written.value==sum(r*(8-i)*(width//8)for i,r in enumerate(rr)),'exact compiled rank/byte bounds');b=out[:written.value].tobytes();stats['compile_copy_ns']+=perf_counter_ns()-t;stats['native_compile_calls']+=1
    return rr,b
def compile(l,k,stats=None):
    if stats is None:stats=Counter()
    require(k==8,'frozen exact modular image width');t=perf_counter_ns();g=adic.generators(l,k);stats['compile_generators_ns']+=perf_counter_ns()-t;r,raw=compile_raw(g,l.width,stats);pin=l.pin();z=basis.Plan(pin,l.width,k,r,raw,basis.plan_pin(pin,l.width,k,r,raw));require(z.intact(l,k),'independently pinned native geometry plan candidate')
    return z
def work_bound(l,k):
    require(k==8,'fixed compile width');a,n,b=sizes(l.width,l.r)
    # Native arrays + input, returned copy, Python independently generated bits,
    # conservative source-neutral geometry objects, zlib workspace inherited.
    return basis.work_bound(l,k)+a+n*8+b+STACK_BOUND

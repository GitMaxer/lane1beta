"""Exact native descriptor candidate from actual numeric spectrum y only."""
import ctypes,os
from functools import lru_cache
from collections import Counter
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_geometric_bitplanes_jan01 import bitpack
from ..purple_native_adic_compile_jan01 import compiler
LIB_ENV='PURPLE_ADIC_ENCODE_LIB'
STACK_BOUND=12288
@lru_cache(maxsize=1)
def _load(path):
    require(type(path)is str and path,'explicit trusted native encoder path')
    t=perf_counter_ns();lib=ctypes.CDLL(path);f=lib.purple_adic_image_encode
    f.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint16),ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t),ctypes.c_uint,ctypes.c_uint,ctypes.c_uint);f.restype=ctypes.c_int
    return lib,f,perf_counter_ns()-t
def status():
    path=os.environ.get(LIB_ENV)
    if not path:return dict(available=False,reason='explicit library not supplied')
    try:lib,f,ns=_load(path);return dict(available=True,cold_load_ns=ns,stack_bound=STACK_BOUND,maximum_workspace_words=compiler.MAX_WORDS,maximum_descriptor_bytes=512)
    except (ValueError,OSError,AttributeError)as exc:return dict(available=False,reason=type(exc).__name__)
def descriptor(l,y,stats=None):
    if stats is None:stats=Counter()
    require(type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.all(y%2==0)and np.all(y>=-bitpack.MAX//2)and np.all(y<=bitpack.MAX//2),'exact even bounded spectrum')
    t=perf_counter_ns();g=adic.generators(l,8);z=adic.planes(y//2,8);stats['encode_generators_ns']+=perf_counter_ns()-t
    t=perf_counter_ns();c=len(g);input_len,nwords,_=compiler.sizes(l.width,c);nb=l.width//8;raw=b''.join(v.to_bytes(nb,'little')for col in g for v in col);target=b''.join(v.to_bytes(nb,'little')for v in z);require(len(raw)==input_len and len(target)==8*nb,'canonical exact encoder input')
    path=os.environ.get(LIB_ENV);require(path,'explicit native encoder requested');lib,f,ns=_load(path)
    out=np.empty(c,dtype=np.uint8);work=np.empty(nwords,dtype=np.uint64);ranks=(ctypes.c_uint16*8)();written=ctypes.c_size_t(0);a=ctypes.c_char_p(raw);b=ctypes.c_char_p(target);o=ctypes.c_void_p(out.ctypes.data);w=ctypes.c_void_p(work.ctypes.data)
    stats['encode_marshal_ns']+=perf_counter_ns()-t;stats['encode_buffer_peak']=max(stats['encode_buffer_peak'],input_len+len(target)+c+nwords*8+STACK_BOUND)
    t=perf_counter_ns();code=f(a,len(raw),b,len(target),o,c,ranks,8,w,nwords,ctypes.byref(written),l.width,8,c);stats['encode_kernel_ns']+=perf_counter_ns()-t;require(code==0 and 0<=written.value<=c,'native target outside exact image or refused')
    t=perf_counter_ns();r=tuple(map(int,ranks));b=out[:written.value].tobytes();require(all(0<=a<=c for a in r)and len(b)==(sum(r)+7)//8 and int.from_bytes(b,'little')>>sum(r)==0,'exact canonical native descriptor');stats['encode_copy_ns']+=perf_counter_ns()-t;stats['native_encoder_calls']+=1
    return b,r
def encode_fixed(l,y,stats=None):
    b,r=descriptor(l,y,stats);return adic.MAGIC+b'\x08'+len(b).to_bytes(2,'little')+b+bitpack.pack(y//512)
def work_bound(l):
    a,n,_=compiler.sizes(l.width,l.r);return adic.work_bound(l,8)+a+n*8+l.width+l.r+STACK_BOUND+(512<<10)

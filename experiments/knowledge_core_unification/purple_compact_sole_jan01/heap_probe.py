"""Fresh process per architecture; retained object graph and process memory.

Reachable heap is de-duplicated sys.getsizeof across instance/container
objects, NumPy owning storage/base chains and mapping proxies. Excludes
global modules/classes/functions and allocator/BLAS overhead; RSS separately.
"""
import json,sys,gc,resource,tracemalloc,types
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from ..hkb.superposition import Memory,Page
from ..hkb.hybrid_pages import HybridPage
from ..hkb.compact_hybrid import CompactPage
from ..hkb.hybrid_benchmark import key
from ..hkb.bound_world import read_packet
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_compact_issued_jan01.adapter import common_wire
from ..purple_compact_issued_jan01.benchmark import make
from .carrier import CompactM
from .benchmark import Arm

SKIP=(type,types.ModuleType,types.FunctionType,types.BuiltinFunctionType,types.MethodType,types.CodeType)
def retained(*roots):
    stack=list(roots);seen=set();total=0;counts=Counter();arrays=0;raw_signal=0;compact_payload=0
    while stack:
        obj=stack.pop()
        if obj is None or isinstance(obj,SKIP)or id(obj)in seen:continue
        seen.add(id(obj))
        try:total+=sys.getsizeof(obj)
        except TypeError:pass
        if type(obj)is Page or type(obj)is HybridPage:
            counts['raw_pages']+=1;raw_signal+=len(obj.signal)
        if type(obj)is CompactPage:counts['compact_pages']+=1;compact_payload+=len(obj.payload)
        if type(obj)is CompactM:counts['compact_m']+=1
        if type(obj)is Memory:counts['raw_m']+=1
        if isinstance(obj,np.ndarray):
            counts['arrays']+=1;arrays+=obj.nbytes
            if obj.base is not None:stack.append(obj.base)
        elif isinstance(obj,dict):
            stack.extend(obj.keys());stack.extend(obj.values())
        elif isinstance(obj,(tuple,list,set,frozenset)):
            stack.extend(obj)
        elif isinstance(obj,types.MappingProxyType):
            stack.extend(gc.get_referents(obj))
        elif isinstance(obj,memoryview):stack.append(obj.obj)
        if hasattr(obj,'__dict__'):
            try:stack.append(vars(obj))
            except TypeError:pass
        for cls in type(obj).__mro__:
            for slot in cls.__dict__.get('__slots__',()):
                if isinstance(slot,str)and slot not in ('__dict__','__weakref__')and hasattr(obj,slot):stack.append(getattr(obj,slot))
    return dict(model_bytes=total,objects=len(seen),raw_pages=counts['raw_pages'],raw_m=counts['raw_m'],compact_pages=counts['compact_pages'],compact_m=counts['compact_m'],raw_signal_bytes=raw_signal,compact_payload_bytes=compact_payload,array_count=counts['arrays'],array_nbytes_sum=arrays)

def proc():
    with open('/proc/self/status') as f:rss=int(next(l.split()[1]for l in f if l.startswith('VmRSS:')))
    live,peak=tracemalloc.get_traced_memory()
    return dict(rss_kib=rss,high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,trace_current=live,trace_peak=peak)

def main(mode):
    gc.collect();tracemalloc.start();base=proc();t=perf_counter();arm=None
    if mode=='raw_authority':
        body,states,places,receipts=make(21851,48,'mixed');m=Memory.acquire(body,('sense',),seed=21851);interface=BodyInterface(m,body);gate=interface.gate
        keys=tuple(key(w,places[w])for w in states)
        roots=lambda:(gate,)
        wire=lambda:common_wire(gate,gate.issued.memory,gate.issued.root)
    else:
        arm=Arm(mode,21851,48,'mixed');body=arm.body;gate=arm.gate;states=arm.states;places=arm.places
        keys=tuple(key(w,places[w])for w in states)
        roots=lambda:(gate,arm.co,arm.cache)
        wire=arm.allocation
    build_time=(perf_counter()-t)*1e3;gc.collect();cold=proc()|dict(build_ms=build_time,heap=retained(*roots()),wire=wire(),source_owner_heap=retained(body))
    tracemalloc.reset_peak();t=perf_counter()
    for _ in range(2):
        for start in range(0,len(keys),16):
            if arm:assert all(s=='recovered'for s,f in arm.read_batch(keys[start:start+16]))
            else:
                for k in keys[start:start+16]:assert interface.read(read_packet(k[5],place=k[:3])).geometry['status']=='recovered'
    read_ms=(perf_counter()-t)*1e3;gc.collect();warm=proc()|dict(read_ms=read_ms,heap=retained(*roots()),wire=wire(),cache=arm.cache.accounting()if arm and arm.cache else {})
    tracemalloc.reset_peak();t=perf_counter();ids=[w for w in states if w!='duplicate']
    if arm:arm.refresh(arm.ops('revise',ids))
    else:
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        from ..hkb.bound_world import report
        w=ids[len(ids)//2];state={j:(p[1],p[2],p[0])for j,p in states[w].items()}
        assert interface.write(tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in ('red','blue'))).status=='source_and_memory_current'
        # m was only the initialization local; release it before heap/RSS.
        del m
    refresh_ms=(perf_counter()-t)*1e3;gc.collect();refresh=proc()|dict(refresh_ms=refresh_ms,heap=retained(*roots()),wire=wire())
    if mode.startswith('sole_'):
        assert cold['heap']['raw_pages']==warm['heap']['raw_pages']==refresh['heap']['raw_pages']==0
        assert cold['heap']['raw_m']==warm['heap']['raw_m']==refresh['heap']['raw_m']==0
    tracemalloc.stop();r=dict(mode=mode,base=base,cold=cold,warm=warm,refresh=refresh)
    Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main(sys.argv[1])

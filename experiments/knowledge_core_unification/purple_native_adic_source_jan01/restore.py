"""Native numeric candidate, independently exact original Page reconstruction.
No source values, no source proof shortcut, Python strict W47 fallback.
"""
from collections import Counter
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_shared_basis_jan01.codec import Page,LATTICE,lattice_pack
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_geometric_bitplanes_jan01.bitpack import unpack,MAX
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_adic_bitplanes_jan01.transport import restore as strict_python
from ..purple_native_adic_compile_jan01 import compiler
from ..purple_native_adic_plan_jan01 import kernel as decoder
def candidate(e,p,policy,d,stats=None,work=32<<20):
    if stats is None:stats=Counter()
    require(policy.carrier=='geo'and e.mode==LATTICE and type(p)is bytes and 6<len(p)<=131072 and p[:3]==adic.MAGIC and p[3]==8,'fixed exact modular Page transport')
    l=e.layout(policy);n=int.from_bytes(p[4:6],'little');require(n<=(l.r*8+7)//8 and 6+n<len(p),'bounded descriptor')
    require(compiler.work_bound(l,8)+decoder.WORK<=work,'bounded native source Page reconstruction workspace');stats['source_restore_work_peak']=max(stats['source_restore_work_peak'],compiler.work_bound(l,8)+decoder.WORK)
    sub=Counter();t=perf_counter_ns();plan=compiler.compile(l,8,sub);stats['source_restore_compile_ns']+=perf_counter_ns()-t
    z=decoder.decode_residue(plan,l,p[6:6+n],sub);q=unpack(p[6+n:]);div=512
    require(q.shape==(l.width,)and np.all(q>=-(MAX//2//div))and np.all(q<=MAX//2//div),'bounded quotient spectrum');y=q*div+2*z;lim=2*e.lattice(policy)*Q;require(y.shape==(e.width,)and np.all(y>=-lim)and np.all(y<=lim),'exact original lattice word bounds')
    for k,v in sub.items():stats['source_restore_'+k]=max(stats['source_restore_'+k],v)if k.endswith('_peak')else stats['source_restore_'+k]+v
    # Native candidate is NOT the proof. Reconstruct the independent
    # original canonical Page payload and verify unchanged original seal.
    t=perf_counter_ns();scale=np.sqrt(e.width);payload=lattice_pack(y.astype(float)/(scale*Q),scale,40);require(payload is not None and len(payload)==e.payload_bytes,'original canonical exact bytes')
    out=Page(e.slots,e.width,e.mode,e.meta,payload,e.seal);require(out.valid(policy,d),'independent original authenticated Page seal');stats['source_original_seal_ns']+=perf_counter_ns()-t;stats['source_native_restore_exact']+=1
    return out
def restore(e,p,policy,d,mode='python',stats=None,work=32<<20):
    require(mode in('python','native'),'fixed original reconstruction candidate policy')
    if stats is None:stats=Counter()
    if mode=='native':
        t=perf_counter_ns()
        try:return candidate(e,p,policy,d,stats,work)
        except (ValueError,TypeError,AttributeError,IndexError,OverflowError,OSError):stats['source_native_restore_fallback']+=1
        finally:stats['source_native_restore_ns']+=perf_counter_ns()-t
    return strict_python(e,p,policy,d)

"""Strong unrestricted per-pair linear scope diagnostic at same data.
No issued adapter if full packed model cap rejects. Explicit actual prefix
read diagnostic; source proof standards equal to interaction model.
"""
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import WORK_CAP
from ..purple_hkb_deep_law_jan01.histories import request,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route,recover
from ..purple_hkb_packed_domains_jan01.domains import slots,slot
from .model import PAIR_UNRESTRICTED,fit,guard,values
def compare(tape,guard_tape,lib,work_cap=WORK_CAP):
    t=perf_counter();td,_=tape.arrays(8);gd,_=guard_tape.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate'];a=slots(fx)==0;c=slots(cx)==0;g=slots(gx)==0
    x,y=fx[a],fy[a];z,q=cx[c],cy[c];v,w=gx[g],gy[g];work=0;attempts={};good=[]
    for f in range(lib.n):
        for axis,kind in PAIR_UNRESTRICTED:
            blob,m=fit(lib,f,0,axis,kind,x,y,z,q,work_cap-work);work+=m.get('work',0);attempts[f'{f}:{axis}:{kind}']=m
            if blob is not None:good.append((len(blob),m['cal_max'],f,axis,kind,blob,m))
    if not good:return None,dict(state='no per-pair scope-identified model',attempts=attempts,work=work,wall_ms=(perf_counter()-t)*1000)
    _,_,f,axis,kind,blob,m=min(good,key=lambda z:z[:5]);ok,gm=guard(lib,f,0,axis,kind,blob,v,w);work+=gm.get('work',0)
    ok=ok and work<=work_cap
    out=dict(state='independently guard-qualified per-pair standalone diagnostic'if ok else'independent guard refused',selected=[f,axis,kind],params=len(blob)//8,coeff_bytes=len(blob),target=m,guard=gm,attempts=attempts,work=work,wall_ms=(perf_counter()-t)*1000)
    return (f,axis,kind,blob)if ok else None,out
def held_diagnostic(candidate,mem,w,q,lib,tape,guard_tape):
    if candidate is None:return dict(near_exact=0,wrong=0,refused=sum(slot(s.cell)==0 for s in w.held))
    f,a,k,blob=candidate;out=dict(near_exact=0,wrong=0,refused=0);owner=mem.owner;assert mem.current()and mem.content_current()
    training=(tape,guard_tape)+tuple(lib.source_tapes(f))
    for j,s in enumerate(w.held):
        if slot(s.cell)!=0:continue
        req=request(s);a0=route(owner,req.first);b=route(owner,req.second);rec=recover(mem,req.second)
        if a0 is None or b is None or not same(a0.after,b.before)or rec is None or 8 not in rec[0]or any(set(a0.groups+b.groups).intersection(t._groups)for t in training):out['refused']+=1;continue
        cell=coordinates(a0.row,b.row,req.target,owner.roles);alpha=values(lib,f,a,k,blob,np.asarray([cell]))[0]
        if not 0<=alpha<=1:out['refused']+=1;continue
        val=np.asarray(rec[0][8][1]);p=(1-alpha)*val+alpha*np.roll(val,1);out['near_exact'if np.max(np.abs(p-q[j]))<1e-6 else'wrong']+=1
    return out

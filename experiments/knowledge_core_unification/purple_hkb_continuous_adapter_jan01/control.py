"""Strong full local refit and exact memo controls at same fit/cal/guard.
These nonlinear whole-fit diagnostics are not issued source capabilities.
"""
import numpy as np
from ..purple_hkb_deep_law_jan01.models import select,BYTE_CAP,WORK_CAP
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_packed_domains_jan01.domains import slots,slot
from ..purple_hkb_deep_law_jan01.histories import request,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route,recover
from ..purple_hkb_triple_route_jan01.routes import WHOLE,full_support
def compare(tape,guard,lib,seed):
    td,_=tape.arrays(8);gd,_=guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
    a=slots(fx)==0;c=slots(cx)==0;g=slots(gx)==0;x,y=fx[a],fy[a];z,q=cx[c],cy[c];v,w=gx[g],gy[g]
    out={};accepted={}
    for name,fam,warm in [('cold_tt','tt',None),('warm_A_tt','tt',lib.base(0)),('warm_B_tt','tt',lib.base(1)),('cp','cp',None),('rule','rule',None),('memo','memo',None)]:
        spec,m=select(fam,x,y,z,q,seed,byte_cap=BYTE_CAP,work_cap=WORK_CAP,warm=warm)
        ef=np.abs(spec.predict(x)-y)if spec else np.array([np.inf]);ec=np.abs(spec.predict(z)-q)if spec else np.array([np.inf]);eg=np.abs(spec.predict(v)-w)if spec else np.array([np.inf])
        active=bool(spec and np.isfinite(ef).all()and np.isfinite(ec).all()and np.isfinite(eg).all()and ef.max()<=EPS and ec.max()<=EPS and eg.max()<=EPS and full_support(v,0,WHOLE,0))
        if active:accepted[name]=spec
        out[name]={**m,'strict_fit_max':float(ef.max())if np.isfinite(ef).all()else None,'strict_cal_max':float(ec.max())if np.isfinite(ec).all()else None,'strict_guard_max':float(eg.max())if np.isfinite(eg).all()else None,'guard_active':active}
    out['flat_exact_lookup']=dict(fit_cells=len(x),cal_known=len(set(map(tuple,x))&set(map(tuple,z))),guard_known=len(set(map(tuple,x))&set(map(tuple,v))),guard_active=False,raw_floor=len(x)*(6+8))
    return out,accepted

def held_diagnostic(spec,mem,w,q,tape,guard,lib):
    # Actual prefix routes and field recovery, no fixture coordinate as
    # prediction input. Diagnostic full model is not a source capability.
    out=dict(near_exact=0,wrong=0,refused=0);owner=mem.owner;assert mem.current()and mem.content_current()
    training=(tape,guard)+tuple(lib.tapes)
    for j,s in enumerate(w.held):
        if slot(s.cell)!=0:continue
        req=request(s);a=route(owner,req.first);b=route(owner,req.second);rec=recover(mem,req.second)
        if a is None or b is None or not same(a.after,b.before)or rec is None or 8 not in rec[0]or any(set(a.groups+b.groups).intersection(t._groups)for t in training):out['refused']+=1;continue
        cell=coordinates(a.row,b.row,req.target,owner.roles);alpha=float(spec.predict(np.asarray([cell]))[0])
        if not 0<=alpha<=1:out['refused']+=1;continue
        val=np.asarray(rec[0][8][1]);p=(1-alpha)*val+alpha*np.roll(val,1);out['near_exact'if np.max(np.abs(p-q[j]))<1e-6 else'wrong']+=1
    return out

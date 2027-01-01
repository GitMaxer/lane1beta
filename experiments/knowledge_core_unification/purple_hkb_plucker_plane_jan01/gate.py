"""One globally bounded projective rank-two plane parent adapter; existing outside leaf gate remains
exact. Packed coefficient record, independent actual source proof, no old
numeric state fallback. Detached candidate, not native runtime.
"""
from dataclasses import dataclass
from struct import Struct
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP,WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot,slots
from ..purple_hkb_mixed_transfer_jan01.gate import check_independent,upper32,EPS
from ..purple_hkb_triple_route_jan01.gate import Gate as Base,proof,ZERO
from ..purple_hkb_triple_route_jan01.routes import WHOLE,mask_for
from .incidence import AXES,FIT_EPS,Candidate,fit_candidate,validate_guard,predict,certificate
HEADER=Struct('<BBBBBBBBffdd32s32s32s')
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    idx:int=0
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return False

def decode(raw):
    require(type(raw)is bytes and len(raw)==HEADER.size+112,'invalid global plane record')
    head=HEADER.unpack_from(raw);f,k,a,b,a2,n,c,g,cm,q,eps,bound,tp,gp,cert=head
    require(k in AXES and all(0<=z<4 for z in (a,b,a2))and len({a,b,a2})==3 and 0<eps<=EPS and 0<=bound<=EPS,'global plane record domain/noise')
    return (*head,raw[HEADER.size:])
def candidate(raw):
    f,k,a,b,a2,n,c,g,cm,q,eps,bound,tp,gp,cert,blob=decode(raw)
    return Candidate(f,k,(a,b,a2),blob,eps)
def make_record(c,m,g,target,guard_hash,cert,bound):
    require(max(m['fit'],m['cal'],g['guard'])<=255 and 0<=bound<=EPS,'global plane source support/cap')
    return HEADER.pack(c.fam,c.axis,*c.anchors,m['fit'],m['cal'],g['guard'],upper32(m['cal_max']),upper32(g['guard_max']),
                       c.fit_eps,bound,target,guard_hash,cert)+c.blob

class Gate:
    __slots__=('base','_record','_handle','_issued')
    def __init__(self,actual,independent,lib):
        self.base=Base(actual,independent,lib);self._record=None;self._handle=None;self._issued=(None,None)
    @property
    def state(self):return self.base.state
    @property
    def tape(self):return self.base.tape
    @property
    def guard(self):return self.base.guard
    @property
    def actual(self):return self.base.actual
    @property
    def independent(self):return self.base.independent
    def current(self):return self.base.current()and self._issued[0]is self._record and self._issued[1]is self._handle
    def _publish(self,raw,h):self._record=raw;self._handle=h;self._issued=(raw,h)
    def initialize(self):
        require(self.current()and self._record is None,'unissued adapter baseline')
        r=self.base.admit(allow_split=False,fit_mode='strict');require(self.size()<=BYTE_CAP,'typed baseline model cap');return r
    def size(self):
        skip={id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes}
        return heap(self,skip)
    def projected(self,record,h,joint=False):
        skip={id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes}
        # Exact prospective graph. Shadow has identical slots; handle points
        # to live owner, skipped only for prospective standalone heap.
        shadow=object.__new__(Gate);shadow.base=self.base;shadow._record=record;shadow._handle=h;shadow._issued=(record,h)
        return heap((self,shadow),skip)if joint else heap(shadow,skip|{id(self)})
    def active_handles(self):
        return tuple(self.base.state.active_handles)+((self._handle,)if self._handle is not None else())
    def row(self,idx):
        if idx==0 and self._record is not None:
            f,k,a,b,a2,n,c,g,cm,q,eps,bound,tp,gp,cert,blob=decode(self._record)
            return (0,WHOLE,0,f,n,c,g,cm,q,tp,gp,cert,blob,3)
        return self.base.row(idx)
    def locate(self,cell):
        if slot(cell)==0 and self._handle is not None:return self._handle
        return self.base.locate(cell)
    def handle_current(self,h):
        if not self.current()or h is not self._handle or h.owner is not self or self._record is None:return False
        f,k,a,b,a2,n,c,g,cm,q,eps,bound,tp,gp,cert,blob=decode(self._record);lib=self.state.library
        return bool(lib.current(f)and tp==proof(self.tape,0,WHOLE,0)and gp==proof(self.guard,0,WHOLE,0)and cert==certificate(lib,candidate(self._record),bound,self.tape,self.guard))
    def alpha(self,cell):
        if slot(cell)!=0 or self._handle is None:return self.base.alpha(cell)
        if not self._handle.current():return float('nan')
        return float(predict(self.state.library,candidate(self._record),np.asarray([cell]))[0])
    def leaf_values(self,h,x):
        if h is not self._handle:return self.base.leaf_values(h,x)
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if h is None or not h.current():return out
        m=slots(x)==0
        if m.any():out[m]=predict(self.state.library,candidate(self._record),x[m])
        return out
    def predictions(self,x):
        x=np.asarray(x);out=self.base.predictions(x)
        if self._handle is not None:
            z=self.leaf_values(self._handle,x);m=np.isfinite(z);out[m]=z[m]
        return out
    def admit(self,fit_eps=FIT_EPS,dual=True):
        t=perf_counter();require(self.current(),'stale global plane source')
        def done(accepted,reason,diag=None,**k):return dict(accepted=accepted,reason=reason,wall_ms=(perf_counter()-t)*1000,**k),diag
        if self._handle is not None:return done(False,'active global plane cannot be replaced')
        if self.base.state.at(0)is not None:return done(False,'already issued fixed parent; preserve exact prior capability',fixed_current=self.base.state.at(0).current())
        lib=self.state.library;check_independent(lib,self.tape,self.guard)
        td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
        require(len(fx)>=64 and len(cx)>=128 and len(gx)>=128 and not len(gd['fit'][0]),'independent source floor')
        require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gx},'independent source coordinates')
        fa=slots(fx)==0;ca=slots(cx)==0;ga=slots(gx)==0;x,y=fx[fa],fy[fa];c,cy0=cx[ca],cy[ca];g,gy0=gx[ga],gy[ga]
        attempts={};eligible=[];diagnostic=[]
        for f in range(lib.n):
            for axis in AXES:
                cand,m=fit_candidate(lib,f,0,axis,x,y,c,cy0,fit_eps,dual=dual);attempts[f'{f}:{axis}']=m
                if cand is not None:
                    d=(m['cal_max'],f,axis,cand,m);diagnostic.append(d)
                    if m['global_accepted']:eligible.append(d)
        # Separate diagnostic preselection (no guard-based re-selection).
        diag=None;dm=None
        if diagnostic:
            _,f,k,dc,dm0=min(diagnostic,key=lambda z:z[:3]);ok,dg=validate_guard(lib,dc,0,g,gy0)
            dm=dict(selected=[f,k],fit=dm0,guard=dg,guard_qualified=ok,non_authoritative=True)
            if ok:diag=dc
        if not eligible:return done(False,'no globally bounded target fit/cal-qualified line',diag,attempts=attempts,diagnostic=dm,heap=self.size())
        _,f,axis,cand,m=min(eligible,key=lambda z:z[:3]);h=Handle(self);bound=float(np.nextafter(m['bound']['global_output_bound'],np.inf))
        if bound>EPS:return done(False,'conservative rounded global bound exceeds EPS',diag,attempts=attempts,diagnostic=dm)
        project=make_record(cand,m,{'guard':0,'guard_max':0.},ZERO,ZERO,ZERO,bound);projected=self.projected(project,h)
        if projected>BYTE_CAP:return done(False,'global plane model cap before independent guard',diag,attempts=attempts,selected=[f,axis],projected=projected,diagnostic=dm)
        ok,gm=validate_guard(lib,cand,0,g,gy0)
        if not ok:return done(False,'independent global plane guard refusal',diag,attempts=attempts,selected=[f,axis],guard=gm,projected=projected,diagnostic=dm)
        raw=make_record(cand,m,gm,proof(self.tape,0,WHOLE,0),proof(self.guard,0,WHOLE,0),certificate(lib,cand,bound,self.tape,self.guard),bound)
        require(len(raw)==len(project),'prospective record byte width')
        joint=self.projected(raw,h,True)
        if self.projected(raw,h)>BYTE_CAP or joint>2*BYTE_CAP:return done(False,'global plane final model cap',diag,attempts=attempts,selected=[f,axis],guard=gm,projected=projected,joint=joint,diagnostic=dm)
        old=(self._record,self._handle,self._issued);self._publish(raw,h)
        if self.size()>BYTE_CAP or not h.current():self._record,self._handle,self._issued=old;raise ValueError('global plane capability publication failure')
        return done(True,'independently qualified globally noise-bounded ranktwo plane',diag,attempts=attempts,selected=[f,axis],global_bound=bound,params=len(cand.blob)//8,guard=gm,projected=projected,heap=self.size(),joint=joint,record_bytes=len(raw),diagnostic=dm)
    def transact(self,which,ops):
        require(self.current(),'stale typed source state');old=self._record;h=self._handle
        affected,res=self.base.transact(which,ops)
        if old is not None:
            f,k,a,b,a2,n,c,g,cm,q,eps,bound,tp,gp,cert,blob=decode(old)
            if tp!=proof(self.tape,0,WHOLE,0)or gp!=proof(self.guard,0,WHOLE,0):
                self._publish(None,None);require(0 not in affected,'duplicate typed/fixed parent');affected.append(0)
            else:require(self._record is old and self._handle is h and h.current(),'unrelated typed proof changed')
        return affected,res
    def invalidate_sources(self):
        affected=self.base.invalidate_sources()
        if self._record is not None and not self.state.library.current(decode(self._record)[0]):self._publish(None,None);affected.append(0)
        return affected
    def replace_prior(self,i,new):
        require(self._record is None or decode(self._record)[0]!=i,'invalidate typed prior dependency first')
        self.base.replace_prior(i,new)

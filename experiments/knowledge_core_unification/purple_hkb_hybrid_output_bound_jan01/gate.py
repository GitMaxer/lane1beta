"""Detached immutable output-bound capability. Proof class and direct-needed
category mask explicit in packed record, source and guard exact pins. No
runtime promotion; source facts have separate priority in actual read.
"""
from dataclasses import dataclass
from struct import Struct
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_packed_domains_jan01.domains import slot,slots
from ..purple_hkb_mixed_transfer_jan01.gate import check_independent,upper32,EPS
from ..purple_hkb_triple_route_jan01.gate import Gate as Base,proof,ZERO
from ..purple_hkb_triple_route_jan01.routes import WHOLE
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS,AXES
from .proof import MODULE,Unrestricted,prediction,fit_candidate,validate_guard,certificate,fit_unrestricted,guard_unrestricted,cert_unrestricted
HEADER=Struct('<BBBBBBBBBBBffdd32s32s32s')
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    idx:int=0
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return False

def decode(raw):
    require(type(raw)is bytes and len(raw)>=HEADER.size,'invalid hybrid output record')
    h=HEADER.unpack_from(raw);rank,f,k,a,b,a2,n,c,g,mask,lp,cm,q,eps,bound,tp,gp,cert=h
    require(rank in (1,2,3)and len(raw)==HEADER.size+(80 if rank==1 else 112 if rank==2 else 128),'invalid hybrid numeric width')
    anchors=tuple((a,b,a2)[:rank+1])if rank!=3 else()
    require(k in AXES and (rank==3 and(a,b,a2)==(255,255,255)and mask==15 or rank!=3 and len(set(anchors))==rank+1 and all(0<=j<4 for j in anchors)and(rank==2 or a2==255))and 0<=mask<16 and lp in (0,1)and 0<eps<=EPS and 0<=bound<=EPS,'invalid hybrid output proof domain')
    return (*h,raw[HEADER.size:])
def candidate(raw):
    rank,f,k,a,b,a2,n,c,g,mask,lp,cm,q,eps,bound,tp,gp,cert,blob=decode(raw)
    return Unrestricted(f,k,(),blob,eps)if rank==3 else MODULE[rank].Candidate(f,k,tuple((a,b,a2)[:rank+1]),blob,eps)
def make_record(c,rank,m,g,target,guard_hash,cert,bound,lp):
    require(max(m['fit'],m['cal'],g['guard'])<=255 and 0<=bound<=EPS,'hybrid output source support/cap')
    anchors=c.anchors+(255,)*(3-len(c.anchors));return HEADER.pack(rank,c.fam,c.axis,*anchors,m['fit'],m['cal'],g['guard'],m['mask'],int(lp),upper32(m['cal_max']),upper32(g['guard_max']),c.fit_eps,bound,target,guard_hash,cert)+c.blob

class Gate:
    __slots__=('base','_record','_handle','_issued')
    rank=1
    def __init__(self,actual,independent,lib):self.base=Base(actual,independent,lib);self._record=None;self._handle=None;self._issued=(None,None)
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
        require(self.current()and self._record is None,'unissued hybrid baseline');r=self.base.admit(allow_split=False,fit_mode='strict');require(self.size()<=BYTE_CAP,'hybrid baseline model cap');return r
    def size(self):return heap(self,{id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes})
    def projected(self,record,h,joint=False):
        skip={id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes};shadow=object.__new__(type(self));shadow.base=self.base;shadow._record=record;shadow._handle=h;shadow._issued=(record,h)
        return heap((self,shadow),skip)if joint else heap(shadow,skip|{id(self)})
    def active_handles(self):return tuple(self.base.state.active_handles)+((self._handle,)if self._handle is not None else())
    def row(self,idx):
        if idx==0 and self._record is not None:
            rank,f,k,a,b,a2,n,c,g,mask,lp,cm,q,eps,bound,tp,gp,cert,blob=decode(self._record);return (0,WHOLE,0,f,n,c,g,cm,q,tp,gp,cert,blob,4+rank)
        return self.base.row(idx)
    def locate(self,cell):return self._handle if slot(cell)==0 and self._handle is not None else self.base.locate(cell)
    def _cert(self,lib,c,mask,lp,bound):return cert_unrestricted(lib,c,lp,bound,self.tape,self.guard)if self.rank==3 else certificate(lib,c,self.rank,mask,lp,bound,self.tape,self.guard)
    def handle_current(self,h):
        if not self.current()or h is not self._handle or h.owner is not self or self._record is None:return False
        rank,f,k,a,b,a2,n,c,g,mask,lp,cm,q,eps,bound,tp,gp,cert,blob=decode(self._record);lib=self.state.library
        return bool(rank==self.rank and lib.current(f)and tp==proof(self.tape,0,WHOLE,0)and gp==proof(self.guard,0,WHOLE,0)and cert==self._cert(lib,candidate(self._record),mask,lp,bound))
    def alpha(self,cell):
        if slot(cell)!=0 or self._handle is None:return self.base.alpha(cell)
        if not self._handle.current():return float('nan')
        return float(prediction(self.state.library,candidate(self._record),self.rank,np.asarray([cell]))[0])
    def leaf_values(self,h,x):
        if h is not self._handle:return self.base.leaf_values(h,x)
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if h is None or not h.current():return out
        m=slots(x)==0
        if m.any():out[m]=prediction(self.state.library,candidate(self._record),self.rank,x[m])
        return out
    def predictions(self,x):
        x=np.asarray(x);out=self.base.predictions(x)
        if self._handle is not None:
            z=self.leaf_values(self._handle,x);m=np.isfinite(z);out[m]=z[m]
        return out
    def _guard(self,lib,c,m,x,y):return guard_unrestricted(lib,c,x,y)if self.rank==3 else validate_guard(lib,c,self.rank,m['mask'],x,y)
    def admit(self,fit_eps=FIT_EPS,lp=True):
        t=perf_counter();require(self.current(),'stale hybrid source')
        def done(accepted,reason,diag=None,**k):return dict(accepted=accepted,reason=reason,wall_ms=(perf_counter()-t)*1000,**k),diag
        if self._handle is not None:return done(False,'active hybrid cannot be replaced')
        if self.base.state.at(0)is not None:return done(False,'already issued fixed parent; preserve exact prior capability',fixed_current=self.base.state.at(0).current())
        lib=self.state.library;check_independent(lib,self.tape,self.guard);td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
        require(len(fx)>=64 and len(cx)>=128 and len(gx)>=128 and not len(gd['fit'][0]),'independent source floor');require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gx},'independent source coordinates')
        fa=slots(fx)==0;ca=slots(cx)==0;ga=slots(gx)==0;x,y=fx[fa],fy[fa];c,cy0=cx[ca],cy[ca];g,gy0=gx[ga],gy[ga];attempts={};eligible=[];diagnostic=[]
        for f in range(lib.n):
            for k in AXES:
                cand,m=fit_unrestricted(lib,f,k,x,y,c,cy0,fit_eps,lp)if self.rank==3 else fit_candidate(lib,f,k,self.rank,x,y,c,cy0,fit_eps,lp);attempts[f'{f}:{k}']=m
                if cand is not None:
                    v=(m['cal_max'],f,k,cand,m);diagnostic.append(v)
                    if m['global_accepted']:eligible.append(v)
        diag=dm=None
        if diagnostic:
            _,f,k,dc,dm0=min(diagnostic,key=lambda z:z[:3]);ok,dg=self._guard(lib,dc,dm0,g,gy0);dm=dict(selected=[f,k],fit=dm0,guard=dg,guard_qualified=ok,non_authoritative=True)
            if ok:diag=dc
        if not eligible:return done(False,'no qualified finite hybrid output bound',diag,attempts=attempts,diagnostic=dm,heap=self.size())
        _,f,k,cand,m=min(eligible,key=lambda z:z[:3]);h=Handle(self);bound=float(np.nextafter(m['bound']['global_output_bound'],np.inf))
        if bound>EPS:return done(False,'rounded bound exceeds EPS',diag,attempts=attempts,diagnostic=dm)
        project=make_record(cand,self.rank,m,{'guard':0,'guard_max':0.},ZERO,ZERO,ZERO,bound,lp);projected=self.projected(project,h)
        if projected>BYTE_CAP:return done(False,'hybrid model cap before guard',diag,attempts=attempts,selected=[f,k],projected=projected,diagnostic=dm)
        ok,gm=self._guard(lib,cand,m,g,gy0)
        if not ok:return done(False,'independent hybrid guard refusal',diag,attempts=attempts,selected=[f,k],guard=gm,projected=projected,diagnostic=dm)
        raw=make_record(cand,self.rank,m,gm,proof(self.tape,0,WHOLE,0),proof(self.guard,0,WHOLE,0),self._cert(lib,cand,m['mask'],lp,bound),bound,lp);require(len(raw)==len(project),'prospective record byte width');joint=self.projected(raw,h,True)
        if self.projected(raw,h)>BYTE_CAP or joint>2*BYTE_CAP:return done(False,'hybrid final model cap',diag,attempts=attempts,selected=[f,k],guard=gm,projected=projected,joint=joint,diagnostic=dm)
        old=(self._record,self._handle,self._issued);self._publish(raw,h)
        if self.size()>BYTE_CAP or not h.current():self._record,self._handle,self._issued=old;raise ValueError('hybrid publication failure')
        return done(True,'independently qualified finite hybrid output bound',diag,attempts=attempts,selected=[f,k],global_bound=bound,params=len(cand.blob)//8,direct_mask=m['mask'],proof=m.get('proof','incidence alone'),guard=gm,projected=projected,heap=self.size(),joint=joint,record_bytes=len(raw),diagnostic=dm)
    def transact(self,which,ops):
        require(self.current(),'stale hybrid source state');old=self._record;h=self._handle;affected,res=self.base.transact(which,ops)
        if old is not None:
            rank,f,k,a,b,a2,n,c,g,mask,lp,cm,q,eps,bound,tp,gp,cert,blob=decode(old)
            if tp!=proof(self.tape,0,WHOLE,0)or gp!=proof(self.guard,0,WHOLE,0):self._publish(None,None);require(0 not in affected,'duplicate parent');affected.append(0)
            else:require(self._record is old and self._handle is h and h.current(),'unrelated hybrid proof changed')
        return affected,res
    def invalidate_sources(self):
        affected=self.base.invalidate_sources()
        if self._record is not None and not self.state.library.current(decode(self._record)[1]):self._publish(None,None);affected.append(0)
        return affected
    def replace_prior(self,i,new):
        require(self._record is None or decode(self._record)[1]!=i,'invalidate hybrid prior dependency first');self.base.replace_prior(i,new)
class PlaneGate(Gate):
    __slots__=();rank=2
class DirectGate(Gate):
    __slots__=();rank=3

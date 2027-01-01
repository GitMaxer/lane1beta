"""One typed continuous interaction parent adapter; existing outside leaf gate remains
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
from ..purple_hkb_mixed_transfer_jan01.gate import check_independent,upper32
from ..purple_hkb_triple_route_jan01.gate import Gate as Base,proof,ZERO
from ..purple_hkb_triple_route_jan01.routes import WHOLE,mask_for
from .model import SINGLE,TYPED,UNRESTRICTED,PAIR,ADD,PAIR_UNRESTRICTED,NAMES,features,fit,guard,values,certificate
HEADER=Struct('<BBBBBBff32s32s32s')
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    idx:int=0
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return False

def decode(raw):
    require(type(raw)is bytes and len(raw)>=HEADER.size,'invalid typed adapter record')
    head=HEADER.unpack_from(raw);blob=raw[HEADER.size:]
    require(32<=len(blob)<=512 and len(blob)%32==0,'interaction coefficient byte bound')
    return (*head,blob)

def make_record(fam,axis,kind,m,g,target,guard_hash,cert,blob):
    require(max(m['fit'],m['cal'],g['guard'])<=255,'typed source support count cap')
    return HEADER.pack(fam,axis,kind,m['fit'],m['cal'],g['guard'],upper32(m['cal_max']),upper32(g['q']),target,guard_hash,cert)+blob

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
            f,a,k,n,c,g,cm,q,tp,gp,cert,blob=decode(self._record)
            return (0,WHOLE,0,f,n,c,g,cm,q,tp,gp,cert,blob,2)
        return self.base.row(idx)
    def locate(self,cell):
        if slot(cell)==0 and self._handle is not None:return self._handle
        return self.base.locate(cell)
    def handle_current(self,h):
        if not self.current()or h is not self._handle or h.owner is not self or self._record is None:return False
        f,a,k,n,c,g,cm,q,tp,gp,cert,blob=decode(self._record);lib=self.state.library
        return bool(lib.current(f)and len(blob)==4*features(lib,f,a,k).shape[1]*8 and
                    tp==proof(self.tape,0,WHOLE,0)and gp==proof(self.guard,0,WHOLE,0)and cert==certificate(lib,f,0,a,k,blob,self.tape,self.guard))
    def alpha(self,cell):
        if slot(cell)!=0 or self._handle is None:return self.base.alpha(cell)
        if not self._handle.current():return float('nan')
        f,a,k,*_,blob=decode(self._record);return float(values(self.state.library,f,a,k,blob,np.asarray([cell]))[0])
    def leaf_values(self,h,x):
        if h is not self._handle:return self.base.leaf_values(h,x)
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if h is None or not h.current():return out
        f,a,k,*_,blob=decode(self._record);m=slots(x)==0
        if m.any():out[m]=values(self.state.library,f,a,k,blob,x[m])
        return out
    def predictions(self,x):
        x=np.asarray(x);out=self.base.predictions(x)
        if self._handle is not None:
            z=self.leaf_values(self._handle,x);m=np.isfinite(z);out[m]=z[m]
        return out
    def admit(self,arm='interaction',work_cap=WORK_CAP,proof_screen=True):
        t=perf_counter();require(self.current(),'stale typed source')
        def done(accepted,reason,**k):return dict(accepted=accepted,reason=reason,wall_ms=(perf_counter()-t)*1000,**k)
        if self._handle is not None:return done(False,'active typed law cannot be replaced')
        if self.base.state.at(0)is not None:return done(False,'already issued fixed parent; preserve exact prior capability',fixed_current=self.base.state.at(0).current())
        lib=self.state.library;check_independent(lib,self.tape,self.guard)
        td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
        require(len(fx)>=64 and len(cx)>=128 and len(gx)>=128 and not len(gd['fit'][0]),'independent source floor')
        require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gx},'independent source coordinates')
        fa=slots(fx)==0;ca=slots(cx)==0;ga=slots(gx)==0;x,y=fx[fa],fy[fa];c,cy0=cx[ca],cy[ca];g,gy0=gx[ga],gy[ga]
        route_map={'single_axis':(SINGLE,)+TYPED,'additive':(SINGLE,)+TYPED+ADD,
                   'interaction':(SINGLE,)+TYPED+PAIR,'unrestricted_pair':(SINGLE,)+UNRESTRICTED+PAIR_UNRESTRICTED}
        require(arm in route_map,'known interaction comparison')
        work=0;attempts={};candidates=[];ordered=[]
        for f in range(lib.n):
            for axis,kind in route_map[arm]:
                try:p=4*features(lib,f,axis,kind).shape[1]
                except (ValueError,np.linalg.LinAlgError):continue
                ordered.append((p,f,axis,kind))
        # Simpler models are chosen before guard by design. Once a full
        # target fit/cal-qualified complexity class exists, more complex
        # classes cannot win and are not evaluated.
        for p,f,axis,kind in sorted(ordered):
            if candidates and p>candidates[0][0]:break
            blob,m=fit(lib,f,0,axis,kind,x,y,c,cy0,work_cap-work,proof_screen);work+=m.get('work',0);attempts[f'{f}:{axis}:{kind}']=m
            if blob is not None:candidates.append((m['params'],m['cal_max'],f,axis,kind,blob,m))
        if not candidates:return done(False,'no independently target fit/cal-qualified typed candidate',attempts=attempts,work=work,heap=self.size())
        _,_,f,axis,kind,blob,m=min(candidates,key=lambda z:z[:5]);h=Handle(self)
        project=make_record(f,axis,kind,m,{'guard':0,'q':0.},ZERO,ZERO,ZERO,blob);projected=self.projected(project,h)
        if projected>BYTE_CAP:return done(False,'typed model cap before independent guard',attempts=attempts,selected=[f,axis,kind],projected=projected,work=work)
        ok,gm=guard(lib,f,0,axis,kind,blob,g,gy0);work+=gm.get('work',0)
        if work>work_cap or not ok:return done(False,'independent typed guard refusal',attempts=attempts,selected=[f,axis,kind],guard=gm,projected=projected,work=work,heap=self.size())
        raw=make_record(f,axis,kind,m,gm,proof(self.tape,0,WHOLE,0),proof(self.guard,0,WHOLE,0),certificate(lib,f,0,axis,kind,blob,self.tape,self.guard),blob)
        require(len(raw)==len(project),'prospective record byte width')
        # No prior adapter retained; old/new payload projection is bounded.
        joint=self.projected(raw,h,True)
        if self.projected(raw,h)>BYTE_CAP or joint>2*BYTE_CAP:return done(False,'typed final model cap',attempts=attempts,selected=[f,axis,kind],guard=gm,projected=projected,joint=joint,work=work)
        old=(self._record,self._handle,self._issued);self._publish(raw,h)
        if self.size()>BYTE_CAP or not h.current():self._record,self._handle,self._issued=old;raise ValueError('typed capability publication failure')
        return done(True,'independently qualified typed continuous proposal',attempts=attempts,selected=[f,axis,kind],basis=NAMES[kind],params=len(blob)//8,guard=gm,
                    projected=projected,heap=self.size(),joint=joint,work=work,record_bytes=len(raw))
    def transact(self,which,ops):
        require(self.current(),'stale typed source state');old=self._record;h=self._handle
        affected,res=self.base.transact(which,ops)
        if old is not None:
            f,a,k,n,c,g,cm,q,tp,gp,cert,blob=decode(old)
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

"""Trusted in-process local pair authority. Exact old/new actual receipt
inventories determine touched categories; no caller-declared touched mask.
Ephemeral issued handles carry bounded serials, no retained old Specs/cache.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_packed_domains_jan01.domains import slot,slots
from ..purple_hkb_mixed_transfer_jan01.gate import check_independent
from ..purple_hkb_triple_route_jan01.gate import Gate as Base
from ..purple_hkb_triple_route_jan01.routes import WHOLE
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from ..purple_hkb_direct_pair_compression_jan01.model import search,guard,cat,categories
from ..purple_hkb_boolean_route_jan01.lookup import design
from .model import decode,seal,certificate,initial,collect,proposal,guard_proof,categorized,root,bucket,upper,MAX_SERIAL,invalidate

# A single owner-local token authorizes transient capability handles. This is
# trusted Python object identity, not an external signature. No retained
# canonical 16-object handle cache; a previously issued handle remains
# current if its category serial and owner token remain exact.
def _handle_factory():
    issue_key=object()
    @dataclass(frozen=True,slots=True,init=False)
    class Handle:
        owner:object
        idx:int
        serial:int
        _token:object
        def __init__(self,key,owner,idx,serial,token):
            require(key is issue_key,'local category handles issued by owner only')
            for k,v in (('owner',owner),('idx',idx),('serial',serial),('_token',token)):object.__setattr__(self,k,v)
        def current(self):
            try:return self.owner.handle_current(self)
            except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return False
        def __copy__(self):raise TypeError('issued handle cannot be copied')
        def __deepcopy__(self,memo):raise TypeError('issued handle cannot be copied')
        def __reduce__(self):raise TypeError('issued handle cannot be serialized')
    def issue(owner,idx,serial,token):return Handle(issue_key,owner,idx,serial,token)
    return Handle,issue
Handle,_issue_handle=_handle_factory()

class Gate:
    max_bases=2
    defer_first=False
    __slots__=('base','_raw','_issued','_stamp','_token')
    def __init__(self,actual,independent,lib):self.base=Base(actual,independent,lib);self._raw=None;self._issued=None;self._stamp=self.base.state;self._token=object()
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
    def current(self):return self.base.current()and self._stamp is self.base.state and self._issued is self._raw
    def _publish(self,raw):self._raw=raw;self._issued=raw;self._stamp=self.base.state
    def _retire(self):self._publish(None);self._token=object()
    def size(self):return heap(self,{id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes})
    def projected(self,raw,joint=False):
        skip={id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes};shadow=object.__new__(type(self));shadow.base=self.base;shadow._raw=raw;shadow._issued=raw;shadow._stamp=self.base.state;shadow._token=self._token
        return heap((self,shadow),skip)if joint else heap(shadow,skip|{id(self)})
    def _checked(self):
        if not self.current()or self._raw is None:return None
        s=decode(self._raw);lib=self.state.library
        return s if lib.current(s.fam)and s.target==root(categorized(self.tape,s.axis))and s.guard==root(categorized(self.guard,s.axis))and s.cert==certificate(lib,s)else None
    def initialize(self):
        require(self.current()and self._raw is None,'unissued local baseline');r=self.base.admit(allow_split=False,fit_mode='strict');self._stamp=self.base.state;require(self.size()<=BYTE_CAP,'local baseline cap');return r
    def admit_initial(self,eps=FIT_EPS,lp=True):
        t=perf_counter();require(self.current()and self._raw is None,'existing local bank cannot be replaced')
        if self.base.state.at(0)is not None:return dict(accepted=False,reason='already issued fixed parent')
        lib=self.state.library;check_independent(lib,self.tape,self.guard);td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate'];require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gx},'independent coordinates')
        fa=slots(fx)==0;ca=slots(cx)==0;x,y=fx[fa],fy[fa];c,cy0=cx[ca],cy[ca];eligible,_,report=search(lib,x,y,c,cy0,eps,'compressed',lp)
        eligible=[v for v in eligible if v[5].precision==4 and categories(v[5].axis)==16]
        if not eligible:return dict(accepted=False,reason='no certified FP32 16-category compressed model',search=report)
        _,_,f,k,r,cand,m,q=min(eligible,key=lambda v:v[:5]);gmask=slots(gx)==0;ok,gm=guard(lib,cand,gx[gmask],gy[gmask]);
        if not ok:return dict(accepted=False,reason='independent guard refusal',guard=gm,search=report)
        s,records=initial(cand,lib,td,gd,self.tape,self.guard,lp);raw=seal(lib,s);projected=self.projected(raw);joint=self.projected(raw,True)
        if projected>BYTE_CAP or joint>2*BYTE_CAP:return dict(accepted=False,reason='initial local bank metadata cap',projected=projected,joint=joint,search=report)
        self._publish(raw);require(self.size()<=BYTE_CAP and self._checked()is not None,'local bank publication')
        return dict(accepted=True,selected=[f,k,r],heap=self.size(),joint=joint,record_bytes=len(raw),numeric_bytes=s.numeric(),active=s.active.bit_count(),proofs=records,search=report,wall_ms=(perf_counter()-t)*1000)
    def active_handles(self):
        s=self._checked();return tuple(self.base.state.active_handles)+tuple(_issue_handle(self,16+k,int(s.serial[k]),self._token)for k in range(s.n())if s.active_at(k))if s is not None else tuple(self.base.state.active_handles)
    def locate(self,cell):
        if slot(cell)!=0:return self.base.locate(cell)
        s=self._checked()
        if s is None:return None
        k=int(cat(np.asarray([cell]),s.axis)[0]);return _issue_handle(self,16+k,int(s.serial[k]),self._token)if s.active_at(k)else None
    def handle_current(self,h):
        if h.owner is not self or h._token is not self._token or not 16<=h.idx<32:return False
        s=self._checked();k=h.idx-16;return bool(s is not None and s.active_at(k)and int(s.serial[k])==h.serial)
    def row(self,idx):
        if idx<16:return self.base.row(idx)
        s=self._checked();k=idx-16;require(s is not None and s.active_at(k),'unissued category')
        # Actual read API family+target proof+uncertainty; per-category full
        # fit/cal/guard measurements remain in source tape, no numeric duplicate.
        t=categorized(self.tape,s.axis)[k];gp=categorized(self.guard,s.axis)[k];td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);res=[];counts=[]
        for x,y in (td['fit'],td['validate'],gd['validate']):
            m=(slots(x)==0)&(cat(x,s.axis)==k);counts.append(int(m.sum()));res.append(float(np.max(abs(.5+design(self.state.library,s.fam,x[m])@s.coefficients(k)-y[m]))))
        return (0,WHOLE,0,s.fam,*counts,res[1],res[2],t,gp,s.cert,b'',9)
    def uncertainty(self,k):
        s=self._checked();return upper(int(s.bounds[k]))if s is not None and 0<=k<s.n()and s.active_at(k)else None
    def alpha(self,cell):
        if slot(cell)!=0:return self.base.alpha(cell)
        s=self._checked()
        if s is None:return float('nan')
        k=int(cat(np.asarray([cell]),s.axis)[0]);return float(.5+design(self.state.library,s.fam,np.asarray([cell]))[0]@s.coefficients(k))if s.active_at(k)else float('nan')
    def leaf_values(self,h,x):
        if not isinstance(h,Handle):return self.base.leaf_values(h,x)
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if not h.current():return out
        s=decode(self._raw);m=(slots(x)==0)&(cat(x,s.axis)==h.idx-16)
        if m.any():out[m]=.5+design(self.state.library,s.fam,x[m])@s.coefficients(h.idx-16)
        return out
    def predictions(self,x):
        x=np.asarray(x);out=self.base.predictions(x);s=self._checked()
        if s is None:return out
        z=cat(x,s.axis)
        for k in range(s.n()):
            m=(slots(x)==0)&(z==k)
            if s.active_at(k)and m.any():out[m]=.5+design(self.state.library,s.fam,x[m])@s.coefficients(k)
        return out
    def transact(self,which,ops):
        require(self.current(),'stale local bank source');oldraw=self._raw;s=self._checked();require(oldraw is None or s is not None,'invalid old issued bank')
        if s is not None:ot=categorized(self.tape,s.axis);og=categorized(self.guard,s.axis)
        # If source rejects transaction, existing state/handle remains exact;
        # no local mutable change happened before actual source CAS.
        affected,res=self.base.transact(which,ops)
        if s is None:self._stamp=self.base.state;return affected,[],res
        try:
            nt=categorized(self.tape,s.axis);ng=categorized(self.guard,s.axis);touch=[k for k in range(s.n())if ot[k]!=nt[k]or og[k]!=ng[k]]
            if not touch:
                self._stamp=self.base.state;require(self._checked()is not None,'unchanged local bank proof');return affected,[],res
            for k in touch:
                invalidate(s,k)
            s.target=root(nt);s.guard=root(ng);raw=seal(self.state.library,s);require(self.projected(raw)<=BYTE_CAP,'local invalidation cap');self._publish(raw);require(self._checked()is not None,'local invalidation proof')
            return affected,touch,res
        except (ValueError,AssertionError,TypeError,np.linalg.LinAlgError):
            # Actual source CAS already committed; retire all parent hypotheses
            # fail-closed rather than pretending to roll source back.
            self._retire();raise
    def admit(self,k):
        t=perf_counter();s=self._checked();require(s is not None and 0<=k<s.n(),'no current local category bank')
        if s.active_at(k):return dict(accepted=False,reason='active category cannot be replaced')
        if int(s.serial[k])>=MAX_SERIAL:return dict(accepted=False,reason='category serial exhausted; permanently retired')
        lib=self.state.library;check_independent(lib,self.tape,self.guard);td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gd['validate'][0]},'independent coordinates');data,meta=collect(lib,s,td,gd,k)
        if data is None:return dict(accepted=False,reason=meta['reason'],support=meta)
        proposals,attempts=proposal(lib,s,k,data,meta,max_bases=self.max_bases,defer_first=self.defer_first)
        if not proposals:return dict(accepted=False,reason='no local fit/cal finite output proof',attempts=attempts)
        def construct(s,cand):
            mode,packed,beta,p=cand
            if mode=='latent':s.latents[k]=packed
            elif mode=='escape':s.patches[k]=packed.astype('<f4').tobytes();s.escaped|=1<<k
            elif mode in ('residual-new','residual-reuse'):
                latent,values,newdir=packed;s.latents[k]=latent
                if newdir is not None:
                    j,v=newdir;require(j not in s.directions and len(s.directions)<self.max_bases,'cannot rewrite active residual or exceed basis cap');s.directions[j]=v;s.values[j]={}
                for j,v in values.items():
                    require(j in s.directions,'unknown residual slot');s.values[j][k]=v
                    if j==0:s.m0|=1<<k
                    else:s.m1|=1<<k
            s.active|=1<<k;s.bounds[k]=bucket(p['bound']);raw=seal(lib,s);return s,raw,self.projected(raw),self.projected(raw,True)
        # Only fit/cal-proved alternatives, exact projected cap before guard.
        # If eager basis investment costs too much, choose valid raw fallback.
        choices=[];selected=None
        for cand in proposals:
            ss,rr,pp,jj=construct(decode(self._raw),cand);choices.append(dict(mode=cand[0],projected=pp,joint=jj))
            if pp<=BYTE_CAP and jj<=2*BYTE_CAP:selected=(cand,ss,rr,pp,jj);break
        if selected is None:return dict(accepted=False,reason='local two-direction/escape model cap; no eviction',attempts=attempts,projected=choices[-1]['projected'],choices=choices)
        cand,s,raw,projected,joint=selected;mode,packed,beta,p=cand
        ok,gm=guard_proof(lib,s,k,beta,data,meta)
        if not ok:return dict(accepted=False,reason='independent category guard mismatch',mode=mode,attempts=attempts,guard=gm,projected=projected)
        self._publish(raw);require(self.size()<=BYTE_CAP and self._checked()is not None,'local bank reissue')
        return dict(accepted=True,mode=mode,attempts=attempts,guard=gm,heap=self.size(),joint=joint,record_bytes=len(raw),numeric_bytes=s.numeric(),active=s.active.bit_count(),escapes=len(s.patches),residuals=sum(len(v)for v in s.values.values()),directions=len(s.directions),basis_dependents={str(j):len(v)for j,v in s.values.items()},residual_numeric={str(j):v.astype('<f4').tobytes().hex()for j,v in s.directions.items()},serial=int(s.serial[k]),uncertainty=upper(int(s.bounds[k])),wall_ms=(perf_counter()-t)*1000)
    def invalidate_sources(self):
        s=decode(self._raw)if self._raw is not None else None;a=self.base.invalidate_sources()
        if s is not None and not self.state.library.current(s.fam):self._retire();return a,list(range(s.n()))
        self._stamp=self.base.state;return a,[]
    def replace_prior(self,i,new):
        require(self._raw is None or decode(self._raw).fam!=i,'invalidate shared source dependency first');self.base.replace_prior(i,new);self._stamp=self.base.state
    def rebind_outside(self,indices):
        require(self.current()and all(i>=2 for i in indices),'outside reissue only')
        if indices:self.base.admit(sorted({i//2 for i in indices}),force_layout=True,only=indices)
        self._stamp=self.base.state;require(self._raw is None or self._checked()is not None,'outside reissue altered local bank')

class DeferredSingle(Gate):
    __slots__=();max_bases=1;defer_first=True

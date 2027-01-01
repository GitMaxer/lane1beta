"""Implicit exact Walsh geometry, affine simplex factors and pair-spectrum reuse.
No dense design/dual retained, no source or decoded values in any cache.
"""
from collections import OrderedDict,Counter
from dataclasses import dataclass,field
from hashlib import sha256,shake_256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.superposition import LIMIT,TOL
from ..hkb.compact_hybrid import decode,_unpack,_scale,_count
from ..hkb.compact_batch import _field_map
from ..hkb.erasure import TANGENT,CENTER
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
_triangular=None
_scipy_checked=False
def _optional_triangular():
    global _triangular,_scipy_checked
    if not _scipy_checked:
        _scipy_checked=True
        try:from scipy.linalg import solve_triangular as solver
        except ImportError:solver=None
        _triangular=solver
    return _triangular

def digest(x):return sha256(encode(x)).digest()

def fwht(x):
    """Unnormalized symmetric Hadamard butterfly, last power-of-two axis.
    Signed integer spectra are exact (at 256/512 width, range <=512).
    """
    out=np.array(x,copy=True);w=out.shape[-1]
    require(w in (256,512),'Walsh width')
    h=1
    while h<w:
        v=out.reshape(-1,w//(2*h),2*h);a=v[:,:,:h].copy();b=v[:,:,h:].copy()
        v[:,:,:h]=a+b;v[:,:,h:]=a-b;h*=2
    return out

def layout_key(page,affine=True):
    return digest([page.width,page.seed,page.geo,[(s.key,s.mask)for s in page.slots],affine])

@dataclass(frozen=True)
class Layout:
    width:int
    seed:int
    geo:str
    n:int
    keys:tuple
    columns:tuple
    sign_bits:bytes
    signature:bytes
    affine:bool
    @classmethod
    def from_page(cls,page,affine):
        require(page.geo in ('hybrid','bound')and page.width in (256,512),'Walsh page geometry')
        cols=[];keys=[];signs=[]
        for s in page.slots:
            keys.append(s.key)
            original=[j for i in s.indices()for j in ((3*i,3*i+1,3*i+2)if page.geo=='hybrid'else(3*i,3*i+1,3*i+2,192+i))]
            c=np.array(original,dtype=np.uint16)
            if page.width==512:c=c*2+c%2
            cols.append(c.astype('<u2').tobytes())
            signs.append(shake_256(encode(['hkb.bind.v1',page.seed,s.key])).digest(page.width//8))
        return cls(page.width,page.seed,page.geo,_count(page.slots),tuple(keys),tuple(cols),b''.join(signs),layout_key(page,affine),affine)
    @property
    def start(self):return self.n if self.geo=='hybrid'else 0
    @property
    def rows(self):return self.width-self.start
    @property
    def k(self):return 3 if self.geo=='hybrid'else 4
    @property
    def t(self):return self.k-1 if self.affine else self.k
    @property
    def q(self):return self.n*self.k
    @property
    def r(self):return self.n*self.t
    def signs(self):
        raw=np.frombuffer(self.sign_bits,np.uint8).reshape(len(self.keys),self.width//8)
        return 1-2*np.unpackbits(raw,axis=1).astype(np.int8)
    def cols(self):return tuple(np.frombuffer(c,'<u2').astype(np.int64)for c in self.columns)
    def transform(self):
        if not self.affine:return np.eye(self.k),np.zeros(self.k)
        if self.geo=='hybrid':return TANGENT[:3,:2],CENTER[:3]
        return TANGENT,CENTER
    def forward(self,raw):
        require(len(raw)==self.q,'Walsh coefficient shape')
        scatter=np.zeros((len(self.keys),self.width),dtype=float);pos=0
        for i,c in enumerate(self.cols()):
            scatter[i,c]=raw[pos:pos+len(c)];pos+=len(c)
        return (np.sum(fwht(scatter)*self.signs(),axis=0)/np.sqrt(self.rows))[self.start:]
    def adjoint(self,signal):
        require(len(signal)==self.rows,'Walsh signal shape')
        full=np.zeros(self.width);full[self.start:]=signal
        transformed=fwht(full[None,:]*self.signs())/np.sqrt(self.rows)
        return np.concatenate([transformed[i,c]for i,c in enumerate(self.cols())])
    def pin_metadata(self):return (self.width,self.seed,self.geo,self.n,self.keys,self.affine,self.signature.hex())
    def bytes(self):return len(self.sign_bits)+sum(map(len,self.columns))+len(encode([self.width,self.seed,self.geo,self.n,self.keys,self.affine]))+32

_PARITY=np.array([i.bit_count()&1 for i in range(512)],dtype=np.int16)
class PairCache:
    """Exact cross-slot spectrum keyed by address pair, width and seed.
    Last anchor cut is cached. Small cut changes add/subtract signed Walsh
    rows exactly; large changes recompute integer FWHT. Masks not needed
    because selecting arbitrary column XORs happens after the spectrum.
    """
    def __init__(self,budget):
        require(type(budget)is int and budget>=0,'pair budget')
        self.budget=budget;self.entries=OrderedDict();self.bytes=0;self.stats=Counter()
    def get(self,layout,i,j,signs):
        key=digest([layout.width,layout.seed,tuple(sorted((layout.keys[i],layout.keys[j])))])
        start=layout.start;w=layout.width;prod=(signs[i]*signs[j]).astype(np.int16)
        old=self.entries.pop(key,None)
        if old is not None:
            self.bytes-=old[-1];previous,payload,pin,_=old
            if pin!=digest([key.hex(),previous,sha256(payload).hexdigest()]):
                old=None;self.stats['invalid']+=1
        t=perf_counter_ns()
        if old is not None and previous==start:
            spectrum=np.frombuffer(payload,'<i2');self.stats['hits']+=1;self.stats['hit_ns']+=perf_counter_ns()-t
        elif old is not None and abs(previous-start)<=4:
            spectrum=np.frombuffer(payload,'<i2').copy()
            sign=1 if start<previous else -1
            for row in range(min(start,previous),max(start,previous)):
                spectrum+=sign*prod[row]*(1-2*_PARITY[np.bitwise_and(np.arange(w),row)])
            self.stats['delta_updates']+=1;self.stats['delta_rows']+=abs(start-previous);self.stats['delta_ns']+=perf_counter_ns()-t
        else:
            prod[:start]=0;spectrum=fwht(prod);self.stats['full_fht']+=1;self.stats['full_fht_ns']+=perf_counter_ns()-t
        data=spectrum.astype('<i2').tobytes();cost=len(data)+72
        if cost<=self.budget:
            while self.bytes+cost>self.budget:
                self.bytes-=self.entries.popitem(last=False)[1][-1];self.stats['evictions']+=1
            self.entries[key]=(start,data,digest([key.hex(),start,sha256(data).hexdigest()]),cost);self.bytes+=cost
            self.stats['peak_bytes']=max(self.stats['peak_bytes'],self.bytes)
        return spectrum
    def accounting(self):return dict(self.stats,bytes=self.bytes,entries=len(self.entries),budget=self.budget)

def exact_gram(layout,pairs):
    """Integer sign Gram; Gram[i,j]=m-2*Hamming, via Walsh XOR spectrum."""
    signs=layout.signs();columns=layout.cols();offsets=np.cumsum([0,*[len(c)for c in columns]])
    g=np.empty((layout.q,layout.q),dtype=np.int16)
    for i,c in enumerate(columns):
        i0,i1=offsets[i:i+2]
        for j in range(i,len(columns)):
            d=columns[j];j0,j1=offsets[j:j+2]
            spec=pairs.get(layout,i,j,signs);block=spec[np.bitwise_xor.outer(c,d)]
            g[i0:i1,j0:j1]=block
            if j!=i:g[j0:j1,i0:i1]=block.T
    require(np.all(np.diag(g)==layout.rows)and np.array_equal(g,g.T),'invalid integer Gram')
    return g

def work_model(layout):
    # Conservative known-array bound (not actual RSS/LAPACK external memory).
    # Includes exact Gram, normalized/projected copies, eig/Cholesky solve
    # arrays and FWHT scatter/sign temporaries. Hard research workspace cap.
    return 8*(5*layout.q**2+8*layout.r**2+10*len(layout.keys)*layout.width)+4096
def dense_work_model(layout):
    return 8*(8*layout.q*layout.rows+8*layout.q**2)+4096

@dataclass(frozen=True)
class Factor:
    layout:Layout
    lower:bytes
    center:bytes
    condition:float
    pin:bytes
    def bytes(self):return self.layout.bytes()+len(self.lower)+len(self.center)+72
    def intact(self):
        return self.pin==digest([self.layout.pin_metadata(),sha256(self.layout.sign_bits).hexdigest(),[sha256(c).hexdigest()for c in self.layout.columns],sha256(self.lower).hexdigest(),sha256(self.center).hexdigest(),self.condition])

def build_factor(layout,pairs):
    g=exact_gram(layout,pairs).astype(float)/layout.rows
    T,C=layout.transform()
    if layout.affine:g=np.einsum('ia,piqj,jb->paqb',T,g.reshape(layout.n,layout.k,layout.n,layout.k),T,optimize=True).reshape(layout.r,layout.r)
    g=(g+g.T)*.5
    ev=np.linalg.eigvalsh(g);norm=max(1.,float(np.max(np.sum(np.abs(g),axis=1))));eps=1e-10*norm
    low=float(ev[0])-eps;high=float(ev[-1])+eps
    if layout.geo=='hybrid':low=min(1.,low);high=max(1.,high)
    if low<=eps or high>LIMIT**2*low:return None
    try:L=np.linalg.cholesky(g)
    except np.linalg.LinAlgError:return None
    residual=float(np.max(np.sum(np.abs(L@L.T-g),axis=1)))
    if not np.isfinite(residual)or residual>eps:return None
    low-=residual;high+=residual
    if low<=eps or high>LIMIT**2*low:return None
    cond=float(np.sqrt(high/low));lower=L[np.tril_indices(layout.r)].astype('<f8').tobytes()
    center=layout.forward(np.tile(C,layout.n)).astype('<f8').tobytes()
    pin=digest([layout.pin_metadata(),sha256(layout.sign_bits).hexdigest(),[sha256(c).hexdigest()for c in layout.columns],sha256(lower).hexdigest(),sha256(center).hexdigest(),cond])
    return Factor(layout,lower,center,cond,pin)

def triangular(lower,rhs,backend='numpy'):
    if backend=='scipy':
        solver=_optional_triangular()
        if solver is not None:return solver(lower.T,solver(lower,rhs,lower=True,check_finite=False),lower=False,check_finite=False)
    # Portable O(r^2 + r*b^2) blocked triangular substitution. Only
    # fixed <=16x16 diagonal blocks are solved by NumPy; no new full solve.
    r=len(rhs);v=np.empty(r);out=np.empty(r);block=16
    for i in range(0,r,block):
        j=min(r,i+block);v[i:j]=np.linalg.solve(lower[i:j,i:j],rhs[i:j]-lower[i:j,:i]@v[:i])
    for j in range(r,0,-block):
        i=max(0,j-block);out[i:j]=np.linalg.solve(lower[i:j,i:j].T,v[i:j]-lower[j:,i:j].T@out[j:])
    return out

class WalshCache:
    """Hard modeled factor+pair retained caps, separate working cap.
    Cache contains geometry only; never source values or decoded fields.
    """
    def __init__(self,factor_budget=1792<<10,pair_budget=256<<10,work_budget=8<<20,*,affine=True,backend='numpy',fallback=True,replacement='lru'):
        require(all(type(x)is int and x>=0 for x in (factor_budget,pair_budget,work_budget))and backend in ('numpy','scipy')and type(affine)is bool and type(fallback)is bool and replacement in ('lru','rank'),'cache policy')
        self.factor_budget=factor_budget;self.work_budget=work_budget;self.affine=affine;self.backend=backend;self.fallback=fallback;self.replacement=replacement
        self.entries=OrderedDict();self.bytes=0;self.pairs=PairCache(pair_budget);self.stats=Counter();self.priorities={};self.floor=0.
    def _cost(self,f):return f.bytes()+(32 if self.replacement=='rank'else 0)
    def _rank(self,f):
        l=f.layout;s=len(l.keys);work=l.r**3+l.q**2+s*(s+1)//2*l.width*int(np.log2(l.width))
        return work/max(1,self._cost(f))
    def get(self,page):
        key=layout_key(page,self.affine)
        if key in self.entries:
            f=self.entries.pop(key)
            if type(f)is Factor and f.layout.signature==key and f.intact():
                self.entries[key]=f;self.stats['hits']+=1
                if self.replacement=='rank':
                    freq,_=self.priorities[key];freq+=1;self.priorities[key]=(freq,self.floor+freq*self._rank(f))
                return f,None
            self.bytes-=self._cost(f);self.priorities.pop(key,None);self.stats['invalid']+=1
        self.stats['misses']+=1;layout=Layout.from_page(page,self.affine);work=work_model(layout)
        self.stats['peak_work_model']=max(self.stats['peak_work_model'],work)
        if work>self.work_budget:self.stats['work_refused']+=1;return None,layout
        self.stats['peak_accepted_work']=max(self.stats['peak_accepted_work'],work);t=perf_counter_ns()
        try:f=build_factor(layout,self.pairs)
        except (ValueError,np.linalg.LinAlgError,OverflowError):f=None
        self.stats['factor_build_ns']+=perf_counter_ns()-t
        if f is None:self.stats['condition_refused']+=1;return None,layout
        self.stats['factor_builds']+=1
        cost=self._cost(f)
        if cost<=self.factor_budget:
            while self.bytes+cost>self.factor_budget:
                if self.replacement=='rank':
                    victim=min(self.entries,key=lambda k:self.priorities[k][1]);_,priority=self.priorities.pop(victim);self.floor=max(self.floor,priority);old=self.entries.pop(victim)
                else:old=self.entries.popitem(last=False)[1]
                self.bytes-=self._cost(old);self.stats['evictions']+=1
            self.entries[key]=f;self.bytes+=cost
            if self.replacement=='rank':self.priorities[key]=(1,self.floor+self._rank(f))
            self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
        return f,layout
    def accounting(self):return dict(self.stats,factor_bytes=self.bytes,factor_entries=len(self.entries),factor_budget=self.factor_budget,pair=self.pairs.accounting(),combined_bytes=self.bytes+self.pairs.bytes,combined_budget=self.factor_budget+self.pairs.budget,work_budget=self.work_budget,affine=self.affine,backend=self.backend,replacement=self.replacement,rank_entries=len(self.priorities),scipy_loaded=_triangular is not None if self.backend=='scipy'else False)

def solve_page(page,f,backend):
    layout=f.layout;n=layout.n;k=0 if layout.geo=='bound'else (6*n+7)//8
    bits=np.unpackbits(np.frombuffer(page.payload[:k],np.uint8),bitorder='little')
    if bits[6*n:].any():return None
    levels=bits[:6*n].reshape(-1,6)@np.array([1,2,4,8,16,32],dtype=np.uint8)if k else np.empty(0,np.uint8)
    x=_unpack(page.payload[k:],layout.rows,page.mode,_scale(page.width,n,page.geo))
    if x is None or not np.isfinite(x).all():return None
    T,C=layout.transform();center=np.frombuffer(f.center,'<f8')
    rhs=(layout.adjoint(x-center).reshape(n,layout.k)@T).ravel()
    lower=np.zeros((layout.r,layout.r));lower[np.tril_indices(layout.r)]=np.frombuffer(f.lower,'<f8')
    y=triangular(lower,rhs,backend)
    if not np.isfinite(y).all():return None
    raw=y.reshape(n,layout.t)@T.T+C
    if np.max(np.abs(layout.forward(raw.ravel())-x))>TOL:return None
    if layout.geo=='hybrid':rows=np.column_stack((raw,levels/63.)).ravel()
    else:
        o=raw[:,3]*63;rounded=np.rint(o)
        if np.max(np.abs(o-rounded))>1e-6 or np.any(rounded<0)or np.any(rounded>63):return None
        raw[:,3]=rounded/63.;rows=raw.ravel()
    return _field_map(page.slots,rows)

def walsh_decode(page,cache,*,audit_reference=False):
    """Geometry-only numeric path; current source admission is separate.
    Optional strict reference parity audit is not used to time normal reads.
    """
    if page.geo=='flat':return decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)
    fac,layout=cache.get(page);layout=fac.layout if fac is not None else layout
    t=perf_counter_ns()
    try:candidate=None if fac is None else solve_page(page,fac,cache.backend)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError,OverflowError):candidate=None;cache.stats['numeric_refused']+=1
    if fac is not None:cache.stats['solve_calls']+=1;cache.stats['solve_ns']+=perf_counter_ns()-t
    if candidate is not None and audit_reference:
        if dense_work_model(layout)>cache.work_budget:
            cache.stats['audit_work_refused']+=1;cache.stats['strict_refused']+=1;return None
        ref=decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)
        if ref is None or candidate.keys()!=ref.keys()or any(not _same_field(candidate[k],ref[k])for k in ref):
            cache.stats['parity_refused']+=1;candidate=None
        else:cache.stats['parity_checks']+=1
    if candidate is not None:return candidate
    if not cache.fallback or layout is None or dense_work_model(layout)>cache.work_budget:
        cache.stats['strict_refused']+=1;return None
    cache.stats['fallbacks']+=1
    return decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)

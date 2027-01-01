"""At most two immutable residual directions for mixed category drift.
Each category chooses measured-proof-qualified sparse basis subset; original
arithmetic untouched if it does not depend on a direction. Rank only format.
"""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from itertools import combinations
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_direct_pair_compression_jan01.model import cat,categories,minimax
from ..purple_hkb_local_pair_bank_jan01.model import initial as old_initial,collect,fit_proof,guard_proof,categorized,root,bucket,upper,MAX_SERIAL,mask,ZERO
HEADER=Struct('<BBBBHHHHd32s32s32s')
@dataclass(slots=True)
class Data:
    fam:int;axis:int;rank:int;lp:bool;active:int;escaped:int;m0:int;m1:int;eps:float
    target:bytes;guard:bytes;cert:bytes
    serial:np.ndarray;bounds:np.ndarray;core:np.ndarray;latents:np.ndarray;patches:dict
    directions:dict;values:dict
    def n(self):return categories(self.axis)
    def coefficients(self,k):
        if k in self.patches:return np.frombuffer(self.patches[k],dtype='<f4').astype(float)
        q=self.core[0].astype(float)+self.latents[k].astype(float)@self.core[1:].astype(float)
        for j in (0,1):
            if k in self.values.get(j,{}):q=q+float(np.frombuffer(self.values[j][k],dtype='<f4')[0])*self.directions[j].astype(float)
        return q
    def active_at(self,k):return bool(self.active&(1<<k))
    def numeric(self):return 4*((self.rank+1)*4+self.n()*self.rank)+16*len(self.patches)+16*len(self.directions)+4*sum(len(v)for v in self.values.values())

def encode_data(s,cert=None):
    n=s.n();require(n==16 and s.rank in (1,2)and 0<=s.active<=mask(n)and s.escaped==sum(1<<k for k in s.patches)and s.m0==sum(1<<k for k in s.values.get(0,{}))and s.m1==sum(1<<k for k in s.values.get(1,{}))and not((s.escaped|s.m0|s.m1)&~s.active)and not(s.escaped&(s.m0|s.m1)),'invalid two-direction masks')
    require(s.serial.shape==(n,)and s.bounds.shape==(n,)and s.core.shape==(s.rank+1,4)and s.latents.shape==(n,s.rank),'invalid two-direction dimensions')
    require(set(s.directions)==set(s.values)=={j for j,m in enumerate((s.m0,s.m1))if m}and all(len(s.patches[k])==16 for k in s.patches)and all(len(v)==4 for a in s.values.values()for v in a.values()),'invalid sparse residual numeric state')
    require(all((s.bounds[k]>0)==s.active_at(k)for k in range(n)),'category uncertainty/status mismatch')
    tail=b''.join(s.directions[j].astype('<f4').tobytes()+b''.join(s.values[j][k]for k in sorted(s.values[j]))for j in sorted(s.directions))
    return HEADER.pack(s.fam,s.axis,s.rank,int(s.lp),s.active,s.escaped,s.m0,s.m1,s.eps,s.target,s.guard,s.cert if cert is None else cert)+s.serial.astype('<u2').tobytes()+s.bounds.astype('u1').tobytes()+s.core.astype('<f4').tobytes()+s.latents.astype('<f4').tobytes()+b''.join(s.patches[k]for k in sorted(s.patches))+tail

def decode(raw):
    require(type(raw)is bytes and len(raw)>=HEADER.size,'invalid packed two-direction bank');f,a,r,lp,active,escaped,m0,m1,eps,t,g,c=HEADER.unpack_from(raw);n=categories(a)
    require(n==16 and r in (1,2)and lp in (0,1)and 0<eps<=EPS and not((escaped|m0|m1)&~active)and not(escaped&(m0|m1)),'invalid two-direction header')
    offset=HEADER.size;serial=np.frombuffer(raw,'<u2',n,offset).copy();offset+=2*n;bounds=np.frombuffer(raw,'u1',n,offset).copy();offset+=n
    core=np.frombuffer(raw,'<f4',(r+1)*4,offset).copy().reshape(r+1,4);offset+=4*(r+1)*4;lat=np.frombuffer(raw,'<f4',n*r,offset).copy().reshape(n,r);offset+=4*n*r
    patches={}
    for k in range(n):
        if escaped&(1<<k):patches[k]=raw[offset:offset+16];offset+=16
    directions={};values={}
    for j,m in enumerate((m0,m1)):
        if not m:continue
        directions[j]=np.frombuffer(raw,'<f4',4,offset).copy();offset+=16;values[j]={}
        for k in range(n):
            if m&(1<<k):values[j][k]=raw[offset:offset+4];offset+=4
    require(offset==len(raw)and np.isfinite(core).all()and np.isfinite(lat).all()and all(np.isfinite(v).all()for v in directions.values())and all(np.isfinite(np.frombuffer(v,'<f4')).all()for v in (*patches.values(),*(v for a in values.values()for v in a.values()))),'invalid packed two-direction numeric state')
    s=Data(f,a,r,bool(lp),active,escaped,m0,m1,eps,t,g,c,serial,bounds,core,lat,patches,directions,values);require(encode_data(s)==raw,'noncanonical two-direction encoding');return s

def certificate(lib,s):
    h=sha256(b'purple-immutable-two-residual-bank-v1'+lib.prior_digest(s.fam)+encode_data(s,ZERO));cells=all_cells(0);z=cat(cells,s.axis);A=design(lib,s.fam,cells);out=np.full(len(cells),np.nan)
    for k in range(s.n()):
        if s.active_at(k):m=z==k;out[m]=.5+A[m]@s.coefficients(k)
    h.update(out.astype('<f8').tobytes());return h.digest()
def seal(lib,s):s.cert=certificate(lib,s);return encode_data(s)

def initial(c,lib,td,gd,tape,guard,lp=True):
    v,r=old_initial(c,lib,td,gd,tape,guard,lp);s=Data(v.fam,v.axis,v.rank,v.lp,v.active,v.escaped,0,0,v.eps,v.target,v.guard,ZERO,v.serial,v.bounds,v.core,v.latents,v.patches,{},{});np.testing.assert_array_equal(np.asarray([s.coefficients(k)for k in range(16)]),np.asarray([v.coefficients(k)for k in range(16)]));return s,r

def invalidate(s,k):
    s.active&=~(1<<k);s.escaped&=~(1<<k);s.patches.pop(k,None);s.bounds[k]=0
    for j in list(s.values):
        s.values[j].pop(k,None)
        if not s.values[j]:del s.values[j];del s.directions[j]
    s.m0&=~(1<<k);s.m1&=~(1<<k);s.serial[k]=min(MAX_SERIAL,int(s.serial[k])+1)

def latent_fit(A,Y,dirs,eps):
    X=A@dirs.T;sv=np.linalg.svd(X,compute_uv=False)
    if len(sv)!=len(dirs)or not sv[0]or sv[-1]/sv[0]<1e-4:return None
    q=np.linalg.lstsq(X,Y,rcond=None)[0];q,_,_=minimax(X,Y,q,eps);return q.astype('<f4')

def subsets(slots):return [q for n in range(1,len(slots)+1)for q in combinations(sorted(slots),n)]
def proposal(lib,s,k,data,meta,allow_new=True,max_bases=2,defer_first=False):
    """Ordered fit/cal-proved alternatives. Eager new basis investment only
    after existing narrower subsets fail; separate fixed defer-first control.
    Caller considers exact cap then ONE independent guard on chosen proposal.
    Never rewrites a live direction or selects by guard/outcomes."""
    attempts=[];old=s.coefficients(k);ok,p=fit_proof(lib,s,k,old,data,meta);attempts.append(('keep',p))
    if ok:return [('keep',None,old,p)],attempts
    D,upper0,(A,y,basis),_,_=data;base=s.core[0].astype(float);dirs=s.core[1:].astype(float);Y=y-.5-A@base
    q=latent_fit(A,Y,dirs,s.eps)
    if q is not None:
        b=base+q.astype(float)@dirs;ok,p=fit_proof(lib,s,k,b,data,meta);attempts.append(('latent',p))
        if ok:return [('latent',q,b,p)],attempts
    def fits(directions,choices,new=None):
        good=[]
        for subset in choices:
            q=latent_fit(A,Y,np.vstack((dirs,*[directions[j].astype(float)for j in subset])),s.eps)
            if q is None:continue
            b=base+q[:s.rank].astype(float)@dirs;values={}
            for i,j in enumerate(subset):v=q[s.rank+i];values[j]=np.float32(v).tobytes();b=b+float(v)*directions[j].astype(float)
            ok,p=fit_proof(lib,s,k,b,data,meta);kind='residual-new'if new is not None else'residual-reuse';attempts.append((kind+':'+','.join(map(str,subset)),p))
            if ok:good.append((len(subset),p['cal_max'],subset,(kind,(q[:s.rank],values,new),b,p)))
        return [v[-1]for v in sorted(good,key=lambda v:v[:3])]
    existing=fits(s.directions,subsets(s.directions));
    # Full actual independent β estimate is raw fallback and candidate new
    # direction source. Existing measurements only, no target/held oracle.
    X=A@basis.T;v=np.linalg.lstsq(X,y-.5,rcond=None)[0];v,_,_=minimax(X,y-.5,v,s.eps);beta=basis.T@v;raw=beta.astype('<f4');b=raw.astype(float);ok,p=fit_proof(lib,s,k,b,data,meta);attempts.append(('escape',p));fallback=[('escape',raw,b,p)]if ok else[]
    if existing:return existing+fallback,attempts
    if allow_new and len(s.directions)<max_bases and (not defer_first or s.patches or s.directions):
        delta=beta-base;normal=delta-dirs.T@np.linalg.lstsq(dirs.T,delta,rcond=None)[0];norm=float(np.linalg.norm(normal))
        if norm>1e-6 and np.isfinite(norm):
            j=next(i for i in range(max_bases)if i not in s.directions);res=(normal/norm).astype('<f4');directions={**s.directions,j:res};choices=[q for q in subsets(directions)if j in q];new=fits(directions,choices,(j,res))
            if new:return new+fallback,attempts
    return fallback,attempts

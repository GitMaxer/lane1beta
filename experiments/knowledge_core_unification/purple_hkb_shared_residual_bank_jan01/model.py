"""One immutable optional shared residual direction for local pair plasticity.
It is a numeric storage basis, not an asserted latent law or imported fact.
Each category independently qualifies measured fit/cal/guard output bounds.
Original path untouched when residual is absent; raw escape or cap refusal.
"""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_direct_pair_compression_jan01.model import cat,categories,minimax
from ..purple_hkb_local_pair_bank_jan01.model import initial as old_initial,collect,fit_proof,guard_proof,categorized,root,bucket,upper,MAX_SERIAL,mask,ZERO
HEADER=Struct('<BBBBHHHd32s32s32s')
@dataclass(slots=True)
class Data:
    fam:int;axis:int;rank:int;lp:bool;active:int;escaped:int;resmask:int;eps:float
    target:bytes;guard:bytes;cert:bytes
    serial:np.ndarray;bounds:np.ndarray;core:np.ndarray;latents:np.ndarray;patches:dict
    residual:np.ndarray|None;resvalues:dict
    def n(self):return categories(self.axis)
    def coefficients(self,k):
        if k in self.patches:return np.frombuffer(self.patches[k],dtype='<f4').astype(float)
        # Exactly original W33 arithmetic path. Do not execute a zero-add
        # residual for an unchanged or original-latent category.
        base=self.core[0].astype(float)+self.latents[k].astype(float)@self.core[1:].astype(float)
        if k in self.resvalues:base=base+float(np.frombuffer(self.resvalues[k],dtype='<f4')[0])*self.residual.astype(float)
        return base
    def active_at(self,k):return bool(self.active&(1<<k))
    def numeric(self):return 4*((self.rank+1)*4+self.n()*self.rank)+16*len(self.patches)+(16+4*len(self.resvalues)if self.residual is not None else 0)

def encode_data(s,cert=None):
    n=s.n();require(n==16 and s.rank in (1,2)and 0<=s.active<=mask(n)and s.escaped==sum(1<<k for k in s.patches)and s.resmask==sum(1<<k for k in s.resvalues)and not((s.escaped|s.resmask)&~s.active)and not(s.escaped&s.resmask),'invalid shared residual masks')
    require(s.serial.shape==(n,)and s.bounds.shape==(n,)and s.core.shape==(s.rank+1,4)and s.latents.shape==(n,s.rank),'invalid shared residual dimensions')
    require(all(len(s.patches[k])==16 for k in s.patches)and all(len(s.resvalues[k])==4 for k in s.resvalues)and ((s.residual is None)==(not s.resmask)),'invalid shared residual numeric state')
    require(all((s.bounds[k]>0)==s.active_at(k)for k in range(n)),'local uncertainty/status mismatch')
    tail=b''if s.residual is None else s.residual.astype('<f4').tobytes()+b''.join(s.resvalues[k]for k in sorted(s.resvalues))
    return HEADER.pack(s.fam,s.axis,s.rank,int(s.lp),s.active,s.escaped,s.resmask,s.eps,s.target,s.guard,s.cert if cert is None else cert)+s.serial.astype('<u2').tobytes()+s.bounds.astype('u1').tobytes()+s.core.astype('<f4').tobytes()+s.latents.astype('<f4').tobytes()+b''.join(s.patches[k]for k in sorted(s.patches))+tail

def decode(raw):
    require(type(raw)is bytes and len(raw)>=HEADER.size,'invalid packed shared residual bank');f,a,r,lp,active,escaped,resmask,eps,t,g,c=HEADER.unpack_from(raw);n=categories(a)
    require(n==16 and r in (1,2)and lp in (0,1)and 0<eps<=EPS and not((escaped|resmask)&~active)and not(escaped&resmask),'invalid shared residual header')
    offset=HEADER.size;serial=np.frombuffer(raw,'<u2',n,offset).copy();offset+=2*n;bounds=np.frombuffer(raw,'u1',n,offset).copy();offset+=n
    core=np.frombuffer(raw,'<f4',(r+1)*4,offset).copy().reshape(r+1,4);offset+=4*(r+1)*4;lat=np.frombuffer(raw,'<f4',n*r,offset).copy().reshape(n,r);offset+=4*n*r
    patches={}
    for k in range(n):
        if escaped&(1<<k):patches[k]=raw[offset:offset+16];offset+=16
    rv={};res=None
    if resmask:
        res=np.frombuffer(raw,'<f4',4,offset).copy();offset+=16
        for k in range(n):
            if resmask&(1<<k):rv[k]=raw[offset:offset+4];offset+=4
    require(offset==len(raw)and np.isfinite(core).all()and np.isfinite(lat).all()and all(np.isfinite(np.frombuffer(v,'<f4')).all()for v in (*patches.values(),*rv.values()))and(res is None or np.isfinite(res).all()),'invalid packed shared residual numeric state')
    s=Data(f,a,r,bool(lp),active,escaped,resmask,eps,t,g,c,serial,bounds,core,lat,patches,res,rv);require(encode_data(s)==raw,'noncanonical shared residual encoding');return s

def certificate(lib,s):
    h=sha256(b'purple-immutable-shared-residual-bank-v1'+lib.prior_digest(s.fam)+encode_data(s,ZERO));cells=all_cells(0);z=cat(cells,s.axis);A=design(lib,s.fam,cells);out=np.full(len(cells),np.nan)
    for k in range(s.n()):
        if s.active_at(k):m=z==k;out[m]=.5+A[m]@s.coefficients(k)
    h.update(out.astype('<f8').tobytes());return h.digest()
def seal(lib,s):s.cert=certificate(lib,s);return encode_data(s)

def initial(c,lib,td,gd,tape,guard,lp=True):
    v,r=old_initial(c,lib,td,gd,tape,guard,lp);s=Data(v.fam,v.axis,v.rank,v.lp,v.active,v.escaped,0,v.eps,v.target,v.guard,ZERO,v.serial,v.bounds,v.core,v.latents,v.patches,None,{})
    np.testing.assert_array_equal(np.asarray([s.coefficients(k)for k in range(16)]),np.asarray([v.coefficients(k)for k in range(16)]));return s,r

def invalidate(s,k):
    s.active&=~(1<<k);s.escaped&=~(1<<k);s.resmask&=~(1<<k);s.patches.pop(k,None);s.resvalues.pop(k,None);s.bounds[k]=0
    if not s.resvalues:s.residual=None
    s.serial[k]=min(MAX_SERIAL,int(s.serial[k])+1)

def latent_fit(A,Y,dirs,eps):
    X=A@dirs.T;sv=np.linalg.svd(X,compute_uv=False)
    if len(sv)!=len(dirs)or not sv[0]or sv[-1]/sv[0]<1e-4:return None
    q=np.linalg.lstsq(X,Y,rcond=None)[0];q,_,_=minimax(X,Y,q,eps);return q.astype('<f4')

def proposal(lib,s,k,data,meta,allow_residual=True):
    """One fit/cal-proved proposal then one independent guard. Raw fallback
    only before guard, and shared direction never changed with dependents."""
    out=[];old=s.coefficients(k);ok,p=fit_proof(lib,s,k,old,data,meta);out.append(('keep',p))
    if ok:return ('keep',None,old,p),out
    D,upper0,(A,y,basis),_,_=data;base=s.core[0].astype(float);dirs=s.core[1:].astype(float);Y=y-.5-A@base
    q=latent_fit(A,Y,dirs,s.eps)
    if q is not None:
        b=base+q.astype(float)@dirs;ok,p=fit_proof(lib,s,k,b,data,meta);out.append(('latent',p))
        if ok:return ('latent',q,b,p),out
    # Actual independent category coefficient estimate, no prior hidden
    # latent author values; direct candidate may be needed as raw fallback.
    X=A@basis.T;v=np.linalg.lstsq(X,y-.5,rcond=None)[0];v,_,_=minimax(X,y-.5,v,s.eps);beta=basis.T@v
    res=s.residual;new=res is None
    if new:
        delta=beta-base;normal=delta-dirs.T@np.linalg.lstsq(dirs.T,delta,rcond=None)[0];norm=float(np.linalg.norm(normal))
        if norm>1e-6 and np.isfinite(norm):res=(normal/norm).astype('<f4')
    if allow_residual and res is not None:
        q=latent_fit(A,Y,np.vstack((dirs,res.astype(float))),s.eps)
        if q is not None:
            # Never fuse zero-add residual into original category path.
            b=base+q[:-1].astype(float)@dirs;b=b+float(q[-1])*res.astype(float);ok,p=fit_proof(lib,s,k,b,data,meta);kind='residual-new'if new else'residual-reuse';out.append((kind,p))
            if ok:return (kind,(q[:-1],q[-1:].astype('<f4').tobytes(),res.copy()if new else None),b,p),out
    packed=beta.astype('<f4');b=packed.astype(float);ok,p=fit_proof(lib,s,k,b,data,meta);out.append(('escape',p))
    if ok:return ('escape',packed,b,p),out
    return None,out

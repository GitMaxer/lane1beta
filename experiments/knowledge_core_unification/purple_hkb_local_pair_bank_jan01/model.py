"""One shared FP32 pair coefficient core, explicit category latents and bounded
raw escape patches. Rank is storage only. Local proof on actual measured rows;
no inference as acquired fact and no fit to independent guard outcomes."""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from time import perf_counter
import math
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_packed_domains_jan01.domains import slot,slots
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_scope_identifiability_jan01.scope import structural_upper,certify_rows
from ..purple_hkb_hybrid_output_bound_jan01.proof import dual_bound
from ..purple_hkb_direct_pair_compression_jan01.model import cat,categories,minimax,axes_of
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix
HEADER=Struct('<BBBBHHd32s32s32s')
# fam,axis,rank,LP,active/escape bitmaps, declared epsilon, exact parent target
# and guard categorized inventory roots, issued packed-state certificate.
ZERO=bytes(32)
MAX_SERIAL=65535

def categorized(tape,axis):
    n=categories(axis);a,b=axes_of(axis);rows=[[]for _ in range(n)]
    for c in leaves(tape.roots[0]):
        if slot(c.cell)!=0:continue
        k=c.cell[a]*SHAPE[b]+c.cell[b];rows[k].append((c.cell,c.part,c.target,c.events,c.groups,c.alphas[0].hex(),c.receipt_proof.hex()))
    # Exact current actual chain inventory, not caller mutation keys or only
    # numeric values. Same-feature duplicate coordinate is never merged.
    for rr in rows:require(len(rr)==len({v[0]for v in rr}),'same-feature duplicate pair category coordinate')
    return tuple(sha256(encode(sorted(v))).digest()for v in rows)
def root(parts):return sha256(b'purple-pair-category-source-v1'+b''.join(parts)).digest()
def mask(n):return (1<<n)-1

def bucket(bound):
    require(np.isfinite(bound)and 0<=bound<=EPS,'local finite output envelope')
    return min(255,max(1,int(math.ceil(np.nextafter(bound/EPS*255,np.inf)))))
def upper(q):return min(EPS,np.nextafter(float(q)*EPS/255,np.inf))

@dataclass(slots=True)
class Data:
    fam:int;axis:int;rank:int;lp:bool;active:int;escaped:int;eps:float
    target:bytes;guard:bytes;cert:bytes
    serial:np.ndarray;bounds:np.ndarray;core:np.ndarray;latents:np.ndarray;patches:dict
    def n(self):return categories(self.axis)
    def coefficients(self,k):
        if k in self.patches:return np.frombuffer(self.patches[k],dtype='<f4').astype(float)
        return self.core[0].astype(float)+self.latents[k].astype(float)@self.core[1:].astype(float)
    def active_at(self,k):return bool(self.active&(1<<k))
    def numeric(self):return 4*((self.rank+1)*4+self.n()*self.rank)+16*len(self.patches)

def encode_data(s,cert=None):
    n=s.n();require(n==16 and s.rank in (1,2)and 0<=s.active<=mask(n)and s.escaped==sum(1<<k for k in s.patches)and not(s.escaped&~s.active),'invalid bank masks')
    require(s.serial.shape==(n,)and s.bounds.shape==(n,)and s.core.shape==(s.rank+1,4)and s.latents.shape==(n,s.rank),'invalid bank dimensions')
    require(all(len(s.patches[k])==16 for k in s.patches),'invalid raw escape width')
    require(all((s.bounds[k]>0)==s.active_at(k)for k in range(n)),'local uncertainty/status mismatch')
    return HEADER.pack(s.fam,s.axis,s.rank,int(s.lp),s.active,s.escaped,s.eps,s.target,s.guard,s.cert if cert is None else cert)+s.serial.astype('<u2').tobytes()+s.bounds.astype('u1').tobytes()+s.core.astype('<f4').tobytes()+s.latents.astype('<f4').tobytes()+b''.join(s.patches[k]for k in sorted(s.patches))
def decode(raw):
    require(type(raw)is bytes and len(raw)>=HEADER.size,'invalid packed bank');f,a,r,lp,active,escaped,eps,t,g,c=HEADER.unpack_from(raw);n=categories(a)
    require(n==16 and r in (1,2)and lp in (0,1)and 0<eps<=EPS and not(escaped&~active),'invalid bank header')
    offset=HEADER.size;serial=np.frombuffer(raw,'<u2',n,offset).copy();offset+=2*n;bounds=np.frombuffer(raw,'u1',n,offset).copy();offset+=n
    core=np.frombuffer(raw,'<f4',(r+1)*4,offset).copy().reshape(r+1,4);offset+=4*(r+1)*4;lat=np.frombuffer(raw,'<f4',n*r,offset).copy().reshape(n,r);offset+=4*n*r
    patches={}
    for k in range(n):
        if escaped&(1<<k):patches[k]=raw[offset:offset+16];offset+=16
    require(offset==len(raw)and np.isfinite(core).all()and np.isfinite(lat).all()and all(np.isfinite(np.frombuffer(v,'<f4')).all()for v in patches.values()),'invalid packed bank numeric state')
    s=Data(f,a,r,bool(lp),active,escaped,eps,t,g,c,serial,bounds,core,lat,patches);require(encode_data(s)==raw,'noncanonical bank encoding');return s

def certificate(lib,s):
    # Actual source roots commit exact categorized chain inventories, packed
    # numeric+serial fields, current pinned source prior and every active
    # categorical prediction. No retained duplicate operator or receipt map.
    h=sha256(b'purple-local-pair-bank-v1'+lib.prior_digest(s.fam)+encode_data(s,ZERO));cells=all_cells(0);z=cat(cells,s.axis);A=design(lib,s.fam,cells);out=np.full(len(cells),np.nan)
    for k in range(s.n()):
        if s.active_at(k):m=z==k;out[m]=.5+A[m]@s.coefficients(k)
    h.update(out.astype('<f8').tobytes());return h.digest()
def seal(lib,s):s.cert=certificate(lib,s);return encode_data(s)

def initial(c,lib,td,gd,tape,guard,lp=True):
    require(c.rank in (1,2)and c.precision==4 and categories(c.axis)==16,'bank needs certified FP32 16-category compact candidate')
    B,V,_=matrix(c.theta(),16,c.rank,c.anchors);s=Data(c.fam,c.axis,c.rank,lp,0,0,c.fit_eps,root(categorized(tape,c.axis)),root(categorized(guard,c.axis)),ZERO,np.zeros(16,dtype='<u2'),np.zeros(16,dtype='u1'),B.astype('<f4'),V.astype('<f4'),{})
    np.testing.assert_array_equal(np.asarray([s.coefficients(k)for k in range(16)]),c.coefficients())
    records=[]
    for k in range(16):
        data,meta=collect(lib,s,td,gd,k)
        if data is None:raise ValueError('initial category support')
        ok,p=fit_proof(lib,s,k,s.coefficients(k),data,meta);require(ok,'initial local proof')
        good,g=guard_proof(lib,s,k,s.coefficients(k),data,meta);require(good,'initial independent guard')
        s.active|=1<<k;s.bounds[k]=bucket(p['bound']);records.append(dict(category=k,fit=p,guard=g))
    return s,records

def collect(lib,s,td,gd,k):
    cells=all_cells(0);d=cells[cat(cells,s.axis)==k];D=design(lib,s.fam,d);upper0=structural_upper(lib,s.fam,d);sets=[];spans={}
    for name,(x,y)in [('fit',td['fit']),('cal',td['validate']),('guard',gd['validate'])]:
        m=(slots(x)==0)&(cat(x,s.axis)==k);x=x[m];y=y[m];A=design(lib,s.fam,x)
        if name!='fit'and set(map(int,x[:,0]))!=set(map(int,d[:,0])):return None,dict(reason='category independent phase support',partition=name)
        if len(x)==0:return None,dict(reason='category missing actual partition',partition=name)
        basis,proof=certify_rows(D,A,upper0);spans[name]=proof
        if basis is None:return None,dict(reason='category actual allowed rowspace insufficient',partition=name,span=proof)
        sets.append((A,y,basis))
    return (D,upper0,*sets),dict(spans=spans,fit=len(sets[0][1]),cal=len(sets[1][1]),guard=len(sets[2][1]))

def fit_proof(lib,s,k,beta,data,meta):
    D,upper0,(A,y,basis),(C,cy,_),(G,gy,_)=data;f=.5+A@beta;c=.5+C@beta;out=.5+D@beta;fe=float(np.max(abs(f-y)));ce=float(np.max(abs(c-cy)));base={**meta,'fit_max':fe,'cal_max':ce}
    if fe>s.eps or ce>EPS or not np.isfinite(out).all()or (out<0).any()or(out>1).any():return False,{**base,'reason':'actual category fit/cal tolerance or mixture'}
    b,m=dual_bound(A,y-.5,beta,D,upper0,s.eps,s.lp);bound=float(b.max())if b is not None else float('inf');ok=bound<=EPS
    return bool(ok),{**base,'bound':bound,'measurement':m,'reason':None if ok else'actual category finite output uncertainty'}
def guard_proof(lib,s,k,beta,data,meta):
    D,upper0,(A,y,basis),(C,cy,_),(G,gy,_)=data;e=float(np.max(abs(.5+G@beta-gy)));ok=e<=EPS;return bool(ok),dict(guard=meta['guard'],guard_span=meta['spans']['guard'],guard_max=e,reason=None if ok else'independent category guard mismatch')

def proposal(lib,s,k,data,meta):
    """Independent fit/cal proof first; exactly one preselected candidate
    reaches independent guard. A guard mismatch cannot select raw fallback."""
    out=[];old=s.coefficients(k);ok,p=fit_proof(lib,s,k,old,data,meta);out.append(('keep',p))
    if ok:return ('keep',None,old,p),out
    D,upper0,(A,y,basis),_,_=data;base=s.core[0].astype(float);dirs=s.core[1:].astype(float);X=A@dirs.T;Y=y-.5-A@base;sv=np.linalg.svd(X,compute_uv=False)
    if len(sv)==s.rank and sv[0] and sv[-1]/sv[0]>=1e-4:
        q=np.linalg.lstsq(X,Y,rcond=None)[0];q,_,_=minimax(X,Y,q,s.eps);packed=q.astype('<f4');b=base+packed.astype(float)@dirs;ok,p=fit_proof(lib,s,k,b,data,meta);out.append(('latent',p))
        if ok:return ('latent',packed,b,p),out
    # Raw escape full four-dimensional category coefficient but still exact
    # independently measured output proof; no stale hidden prior fallback.
    X=A@basis.T;q=np.linalg.lstsq(X,y-.5,rcond=None)[0];q,_,_=minimax(X,y-.5,q,s.eps);packed=(basis.T@q).astype('<f4');b=packed.astype(float);ok,p=fit_proof(lib,s,k,b,data,meta);out.append(('escape',p))
    if ok:return ('escape',packed,b,p),out
    return None,out

"""Research fixed16 integer archive and vectorized shared-gap certification."""
from dataclasses import dataclass
import numpy as np
from .progressive_model_precision import D,encode,unpack4

@dataclass(frozen=True)
class Packed16:
    codes:np.ndarray
    scales:np.ndarray
    layout:str
    max_ref:float
    def __post_init__(self):
        raw=np.asarray(self.codes)
        if raw.shape!=(D+1,D)or not np.issubdtype(raw.dtype,np.integer)or np.any(raw< -32767)or np.any(raw>32767):raise ValueError('bounded signed integer codes')
        a=np.array(raw,dtype='<i2',copy=True);b=np.array(self.scales,float,copy=True)
        if a.shape!=(D+1,D)or self.layout not in ('block','column')or b.shape!=((2,)if self.layout=='block'else(D+1,))or not np.isfinite(b).all()or np.any(b<=0)or not 0<=self.max_ref<=1e6:raise ValueError("qualified packed operator")
        a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,'codes',a);object.__setattr__(self,'scales',b)
    @property
    def bytes(self):return self.codes.nbytes+self.scales.nbytes+9
    def scalemap(self):return np.r_[np.repeat(self.scales[0],D),self.scales[1]]if self.layout=='block'else self.scales
    def radii(self):return np.nextafter(.5*self.scalemap(),np.inf)
    def max_approx(self):return float(np.max(np.max(abs(self.codes.astype(np.int32)),axis=1)*self.scalemap()))
    def project(self,x):
        # NumPy may cast int16 operands internally to float64 for contraction.
        # No decoded float coefficient matrix retained by this object.
        return (np.asarray(x)@self.codes[:-1].T)*self.scalemap()[:-1]
    def target_penalty(self,y2):return (y2@self.codes[-1])*self.scalemap()[-1]

def from_planes(p):
    q=p.high.astype(np.int32)*256+16*np.stack([unpack4(v)for v in p.middle]).astype(np.int32)+np.stack([unpack4(v)for v in p.low]).astype(np.int32)
    return Packed16(q,p.scales,p.layout,p.max_ref)
def from_theta(t,layout):return from_planes(encode(t,layout))

@dataclass(frozen=True)
class GroupInventory:
    groups:tuple
    n:int
    k:int
    membership_bytes:int
    prepared_numeric_bytes:int

def prepare_groups(inv):
    out=[];n=0;prep=0
    for actor in np.unique(inv.actor):
        q=np.flatnonzero(inv.actor==actor);first=q[0];mask=inv.mask[first];cols=np.flatnonzero(mask)
        # Shared supplied inventory is an explicit validated contract, not inferred.
        if not np.all(inv.mask[q]==mask)or not np.all(inv.candidate_ids[q]==inv.candidate_ids[first])or not np.all(inv.y[q]==inv.y[first]):raise ValueError("nonidentical supplied actor candidate rows")
        if len(cols)<3:raise ValueError("too few candidates")
        x=inv.x[q];y=inv.y[first,cols]
        if not np.isfinite(x).all()or not np.isfinite(y).all()or np.max(abs(x))>1e6 or np.max(abs(y))>1e6:raise ValueError("qualified numeric range")
        y2=y*y;y1=abs(y).sum(axis=1);yn=y2.sum(axis=1)
        for a in (q,cols,x,y,y2,y1,yn):a.flags.writeable=False
        out.append((q,cols,x,y,y2,y1,yn));n+=q.nbytes+cols.nbytes;prep+=sum(a.nbytes for a in (x,y,y2,y1,yn))
    return GroupInventory(tuple(out),len(inv.x),inv.mask.shape[1],n,prep)

def _cert_dense(x,y,mask,s,rad,max_ref,max_approx,k,y2=None,y1=None,yn=None):
    """Vectorized shared model bound; y either n*K*D or K*D common."""
    if k not in (1,3)or np.any(mask.sum(axis=1)<k):raise ValueError("complete bounded candidate inventory")
    shared=y.ndim==2
    if y2 is None:y2=y*y
    if y1 is None:y1=abs(y).sum(axis=-1)
    if yn is None:yn=y2.sum(axis=-1)
    i=np.arange(len(x));o=np.argsort(np.where(mask,s,np.inf),axis=1,kind='stable')[:,:k];outside=mask.copy();outside[i[:,None],o]=False
    x1=abs(x).sum(axis=1)[:,None];minimum=np.full(len(x),np.inf);guard=max(1.,max_ref,max_approx)*2**-40
    for j in range(k):
        a=o[:,j]
        ya=y[a]if shared else y[i,a];ya2=y2[a]if shared else y2[i,a]
        d=abs(y-ya[:,None]);p=abs(y2-ya2[:,None]).sum(axis=2)
        e=(2*x1*(d@rad[:-1])+p*rad[-1])/D
        y1a=y1[a]if shared else y1[i,a];yna=yn[a]if shared else yn[i,a]
        er=(2*x1*(y1+y1a[:,None])+yn+yna[:,None])/D*guard+2**-100
        lower=np.nextafter(s-s[i,a,None]-np.nextafter(e+er,np.inf),-np.inf)
        minimum=np.minimum(minimum,np.min(np.where(outside,lower,np.inf),axis=1))
    return o,minimum>0,minimum

def _validate(x,y,p):
    if not np.isfinite(x).all()or not np.isfinite(y).all()or np.max(abs(x))>1e6 or np.max(abs(y))>1e6 or p.max_approx()>1e6:raise ValueError("qualified numeric range")

def padded(inv,p,k):
    _validate(inv.x,inv.y,p)
    z=p.project(inv.x);y2=inv.y**2;s=(-2*np.einsum('nd,nkd->nk',z,inv.y)+p.target_penalty(y2))/D
    o,b,l=_cert_dense(inv.x,inv.y,inv.mask,s,p.radii(),p.max_ref,p.max_approx(),k,y2)
    return s,o,b,l

def grouped(prepared,p,k):
    s=np.zeros((prepared.n,prepared.k));o=np.empty((prepared.n,k),int);ok=np.zeros(prepared.n,bool);lower=np.full(prepared.n,np.inf)
    rad=p.radii();ma=p.max_approx();sm=p.scalemap()
    if ma>1e6:raise ValueError("qualified model range")
    for q,c,x,y,y2,y1,yn in prepared.groups:
        z=(x@p.codes[:-1].T)*sm[:-1];a=(-2*z@y.T+((y2@p.codes[-1])*sm[-1])[None,:])/D
        mask=np.ones(a.shape,bool);b,good,l=_cert_dense(x,y,mask,a,rad,p.max_ref,ma,k,y2,y1,yn)
        s[np.ix_(q,c)]=a;o[q]=c[b];ok[q]=good;lower[q]=l
    return s,o,ok,lower

def grouped_exact(prepared,t):
    s=np.zeros((prepared.n,prepared.k));W=t[:-D].reshape(D,D);p=t[-D:]
    for q,c,x,y,y2,_,_ in prepared.groups:s[np.ix_(q,c)]=(-2*(x@W)@y.T+(y2@p)[None,:])/D
    return s

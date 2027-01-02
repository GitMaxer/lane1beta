"""Nested coefficient bitplanes, explicit shared-model score gap bounds (research)."""
from dataclasses import dataclass
import numpy as np
from .compact_contrastive_operator import D,fast_score

def pack4(x):
    a=np.asarray(x,np.uint8)
    if a.ndim!=1 or len(a)%2 or np.any(a>15):raise ValueError("even nibbles")
    return a[::2]|(a[1::2]<<4)
def unpack4(x):
    a=np.asarray(x,np.uint8);v=np.empty(2*len(a),np.uint8);v[::2]=a&15;v[1::2]=a>>4;return v

@dataclass(frozen=True)
class Planes:
    high:np.ndarray
    middle:np.ndarray
    low:np.ndarray
    scales:np.ndarray
    layout:str
    max_ref:float
    def __post_init__(self):
        for k in ('high','middle','low','scales'):
            a=np.array(getattr(self,k),copy=True);a.flags.writeable=False;object.__setattr__(self,k,a)
    @property
    def bytes(self):return self.high.nbytes+self.middle.nbytes+self.low.nbytes+self.scales.nbytes+8+1
    @property
    def base_bytes(self):return self.high.nbytes+self.scales.nbytes+8+1
    def decode(self,tiers):
        tiers=np.asarray(tiers,int)
        if tiers.shape!=(D+1,)or np.any(~np.isin(tiers,(8,12,16))):raise ValueError("one explicit tier per column and p")
        a=self.high.astype(np.int32)*256
        # The independent mid/low chunks are accessed only for requested columns.
        out=a.astype(float)+127.5;scale=self.scalemap()
        for i,k in enumerate(tiers):
            if k>=12:
                b=unpack4(self.middle[i]).astype(np.int32)*16
                out[i]=a[i]+b+7.5
                if k==16:out[i]=a[i]+b+unpack4(self.low[i]).astype(np.int32)
        # With nearest integer quantization, radius <=128,8,0.5 steps.
        rad=np.nextafter(scale*np.choose((tiers-8)//4,[128.,8.,.5]),np.inf)
        out*=scale[:,None]
        return np.r_[out[:-1].T.ravel(),out[-1]],rad
    def scalemap(self):
        return np.r_[np.repeat(self.scales[0],D),self.scales[1]]if self.layout=='block'else self.scales
    def read_bytes(self,tiers):
        return int(self.base_bytes+6*np.sum((np.asarray(tiers)-8)//4))

def encode(t,layout):
    t=np.asarray(t,float)
    if t.shape!=(D*D+D,) or not np.isfinite(t).all() or layout not in ('block','column'):raise ValueError("known finite operator")
    v=np.vstack((t[:-D].reshape(D,D).T,t[-D:]))
    if layout=='block':sc=np.array([max(np.max(abs(v[:-1]))/32767,np.finfo(float).tiny),max(np.max(abs(v[-1]))/32767,np.finfo(float).tiny)]);sm=np.r_[np.repeat(sc[0],D),sc[1]]
    else:sc=np.maximum(np.max(abs(v),axis=1)/32767,np.finfo(float).tiny);sm=sc
    q=np.clip(np.rint(v/sm[:,None]),-32767,32767).astype(np.int32)
    high=(q//256).astype(np.int8);rem=q%256;mid=np.stack([pack4(z)for z in rem//16]);low=np.stack([pack4(z)for z in rem%16])
    return Planes(high,mid,low,sc,layout,float(max(abs(t))))

def direct(t,layout,bits):
    # Direct independently quantized fixed tier. Payload byte count packed12/16.
    v=np.vstack((t[:-D].reshape(D,D).T,t[-D:]));lim=2**(bits-1)-1
    if layout=='block':
        sc=np.array([max(np.max(abs(v[:-1]))/lim,np.finfo(float).tiny),max(np.max(abs(v[-1]))/lim,np.finfo(float).tiny)]);sm=np.r_[np.repeat(sc[0],D),sc[1]]
    else:sc=np.maximum(np.max(abs(v),axis=1)/lim,np.finfo(float).tiny);sm=sc
    q=np.clip(np.rint(v/sm[:,None]),-lim,lim).astype(np.int32)
    if bits==12:
        h=(q//16).astype(np.int8);l=np.stack([pack4(z)for z in q%16]);qq=h.astype(np.int32)*16+np.stack([unpack4(z)for z in l]);payload=h.nbytes+l.nbytes
    elif bits==16:
        h=q.astype("<i2");qq=h.astype(np.int32);payload=h.nbytes
    else:raise ValueError("fixed direct tier")
    a=qq*sm[:,None];r=np.nextafter(sm*.5,np.inf)
    return np.r_[a[:-1].T.ravel(),a[-1]],r,payload+sc.nbytes+9

def gap(x,y,theta,rad,max_ref,k):
    """Single query complete finite candidate array. Return strict set, ambiguity contributions."""
    if len(y)<k or k not in (1,3) or x.shape!=(D,) or y.shape[1:]!=(D,) or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or not np.isfinite(np.r_[x,y.ravel(),theta,rad,max_ref]).all() or np.max(abs(x))>1e6 or np.max(abs(y))>1e6 or np.max(abs(theta))>1e6 or not 0<=max_ref<=1e6 or np.any(rad<0):raise ValueError("finite complete qualified query")
    s=(-2*(x@theta[:-D].reshape(D,D))@y.T+y*y@theta[-D:])/D
    o=np.argsort(s,kind='stable')[:k];outside=np.ones(len(y),bool);outside[o]=False
    valid=True;minimum=np.inf;credit=np.zeros(D+1)
    x1=np.sum(abs(x));y1=np.sum(abs(y),axis=1);y2=np.sum(y*y,axis=1);gcoef=max(1.,np.max(abs(theta)),max_ref)*2**-40
    for i in o:
        # Each column exact shared remainder bound; p is one chunk.
        c=2*x1*abs(y-y[i])*rad[:-1]/D
        cp=np.sum(abs(y*y-y[i]**2),axis=1)*rad[-1]/D
        C=np.column_stack((c,cp))
        e=np.nextafter(np.sum(C,axis=1)+(2*x1*(y1+y1[i])+y2+y2[i])/D*gcoef+2**-100,np.inf)
        l=np.nextafter(s-s[i]-e,-np.inf);minimum=min(minimum,float(np.min(l[outside],initial=np.inf)))
        ambiguous=outside&(l<=0)
        if ambiguous.any():
            valid=False
            # Max active boundary absolute error contribution; deterministic, no labels.
            credit=np.maximum(credit,np.max(C[ambiguous],axis=0))
    return s,o,valid,minimum,credit

def progressive(x,y,p,k,policy):
    tiers=np.full(D+1,8);rounds=0;trace=[]
    while True:
        t,r=p.decode(tiers);s,o,ok,lb,c=gap(x,y,t,r,p.max_ref,k);rounds+=1;trace.append((tiers.copy(),o.copy(),ok,lb))
        if ok or np.all(tiers==16):return s,o,ok,lb,p.read_bytes(tiers),rounds,tiers,trace
        eligible=tiers<16
        if policy=='global':tiers[eligible]+=4
        elif policy in ('selective1','selective3','selective6','scale3'):
            n=int(policy[-1]);rank=np.where(eligible,c*(1-np.where(tiers==8,8/128,.5/8)), -np.inf)
            if policy=='scale3':rank=np.where(eligible,p.scalemap()*np.where(tiers==8,128.,8.),-np.inf)
            choose=np.argsort(-rank,kind='stable')[:min(n,int(eligible.sum()))];tiers[choose]+=4
        else:raise ValueError("known policy")

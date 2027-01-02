"""Source-only precision allocations for explicit unit-circle phase charts.

Arc extrema follow G81, with conservative numerical guard; no source authority.
"""
from __future__ import annotations
import numpy as np
TAU=2*np.pi
TURN_PAD=2e-10
SCORE_PAD=2e-9
MAX_BITS=8
MODES=('uniform','frequency','random','fit_width','learned_margin','query_greedy')

def _turns(x):
    v=np.asarray(x,float)
    if v.ndim!=2 or not 1<=v.shape[1]<=128 or not np.isfinite(v).all()or (abs(v)>1e6).any():raise ValueError('bounded explicit phase matrix')
    return np.remainder(v,1.)

def codes(turns,bits):
    p=_turns(turns);k=np.asarray(bits)
    if k.dtype.kind not in 'iu' or k.shape not in ((p.shape[1],),p.shape)or (k<1).any()or(k>MAX_BITS).any():raise ValueError('explicit bounded precision')
    L=np.left_shift(1,k.astype(np.int64));return np.minimum(L-1,np.floor(p*L).astype(np.int64))

def _bounds(q,c,k):
    L=np.left_shift(1,k.astype(np.int64));center=(c+.5)/L
    rad=np.minimum(.5,.5/L+2*TURN_PAD)
    d=np.abs(np.remainder(q-center+.5,1.)-.5)
    low=np.maximum(-1.,np.cos(TAU*np.minimum(.5,d+rad))-SCORE_PAD)
    high=np.minimum(1.,np.cos(TAU*np.maximum(0.,d-rad))+SCORE_PAD)
    return low,high

def read_bounds(query,code,bits):
    q=_turns(query);k=np.asarray(bits);c=np.asarray(code)
    if k.dtype.kind not in 'iu'or k.shape not in ((q.shape[1],),q.shape)or (k<1).any()or(k>MAX_BITS).any()or c.shape!=q.shape or c.dtype.kind not in 'iu' or (c<0).any()or(c>=np.left_shift(1,k.astype(np.int64))).any():raise ValueError('valid explicit code and schedule')
    return _bounds(q,c,k)

def aggregate(lo,hi):
    return np.maximum(-1.,np.mean(lo,axis=1)-SCORE_PAD),np.minimum(1.,np.mean(hi,axis=1)+SCORE_PAD)

def exact(query,candidate):
    q=_turns(query);p=_turns(candidate)
    if q.shape!=p.shape:raise ValueError('matched plane inventory')
    return np.mean(np.cos(TAU*(q-p)),axis=1)

def static_read(q,p,allocation):
    c=codes(p,allocation);lo,hi=read_bounds(q,c,allocation)
    return (*aggregate(lo,hi),c)

def optimum(cost,total):
    """Integer DP, fixed total precision and 1..8 bits per plane."""
    a=np.asarray(cost,float)
    if a.ndim!=2 or a.shape[1]!=MAX_BITS or not np.isfinite(a).all()or (a<0).any():raise ValueError('bounded nonnegative cost table')
    m=len(a)
    if not isinstance(total,int) or not m<=total<=MAX_BITS*m:raise ValueError('fixed budget')
    d=np.full(total+1,np.inf);d[0]=0.;trace=np.zeros((m,total+1),np.int8)
    for i in range(m):
        z=np.full_like(d,np.inf)
        for k in range(1,MAX_BITS+1):
            v=d[:-k]+a[i,k-1];better=v<z[k:]
            z[k:][better]=v[better];trace[i,k:][better]=k
        d=z
    if not np.isfinite(d[total]):raise AssertionError('budget infeasible')
    out=np.empty(m,np.int64);j=total
    for i in range(m-1,-1,-1):
        k=int(trace[i,j]);out[i]=k;j-=k
    if j or np.sum(out)!=total:raise AssertionError('DP accounting')
    return out,float(d[total])

def allocation_costs(q,a,b,g,teacher):
    """Exact source phases plus other observed-role teacher order only."""
    from .predictive_geometry_uncertainty import group_weights
    q=_turns(q);a=_turns(a);b=_turns(b);groups=np.asarray(g);t=np.asarray(teacher,float)
    if q.shape!=a.shape or q.shape!=b.shape or groups.shape!=(len(q),)or t.shape!=(len(q),)or not np.all(np.isin(t,(-1.,1.))):raise ValueError('observed source teachers only')
    w=group_weights(groups);d=exact(q,a)-exact(q,b)
    mw=w*np.where(d*t>0,2.,1.)/np.maximum(abs(d),.05);mw/=mw.sum()
    plain=[];margin=[]
    for k in range(1,MAX_BITS+1):
        bits=np.full(q.shape[1],k,np.int64);ca,cb=codes(a,bits),codes(b,bits)
        la,ha=_bounds(q,ca,bits);lb,hb=_bounds(q,cb,bits);z=ha-la+hb-lb
        plain.append(w@z);margin.append(mw@z)
    return np.stack(plain,1),np.stack(margin,1)

def fit_allocations(omega,plain,margin,mean_bits,seed):
    m=len(omega);total=m*mean_bits
    freq=np.sum(np.asarray(omega,float)**2,axis=1)
    factor=2.**(-np.arange(1,MAX_BITS+1))
    rnd=np.random.default_rng(seed).uniform(.25,1.75,m)
    out={'uniform':np.full(m,mean_bits,np.int64)}
    for name,c in [('frequency',freq[:,None]*factor),('random',rnd[:,None]*factor),('fit_width',plain),('learned_margin',margin)]:
        out[name]=optimum(c,total)[0]
    return out

def _gain(q,c,k,lo,hi):
    # Both possible next bits evaluated; actual candidate absent from choice.
    nk=np.minimum(MAX_BITS,k+1)
    l0,h0=_bounds(q,2*c,nk);l1,h1=_bounds(q,2*c+1,nk)
    improvement=(hi-lo)-np.maximum(h0-l0,h1-l1)
    return np.where(k<MAX_BITS,improvement,-np.inf)

def progressive_read(query,candidate,total):
    """Reference sender/decoder simulation. Schedule sees q,current code only.

    At each step chosen plane is passed to the source sender, which returns
    exactly one new bit. No lookahead candidate in scheduling. Counts are
    per candidate, not an already-resident cache.
    """
    q=_turns(query);p=_turns(candidate)
    if p.shape!=q.shape:raise ValueError('same explicit planes')
    n,m=q.shape
    if not isinstance(total,int)or not m<=total<=m*MAX_BITS:raise ValueError('same static bit budget')
    k=np.ones((n,m),np.int64);c=codes(p,k);lo,hi=_bounds(q,c,k);gain=_gain(q,c,k,lo,hi)
    r=np.arange(n)
    for _ in range(total-m):
        j=np.argmax(gain,axis=1)
        if not np.isfinite(gain[r,j]).all():raise AssertionError('budget capacity')
        nextk=k[r,j]+1
        # Sender receives plane index, not a query/target. Reveals one bit.
        observed=np.minimum((1<<nextk)-1,np.floor(p[r,j]*(1<<nextk)).astype(np.int64))
        newbit=observed&1
        nextc=2*c[r,j]+newbit
        k[r,j]=nextk;c[r,j]=nextc
        l,h=_bounds(q[r,j],nextc,nextk);lo[r,j]=l;hi[r,j]=h
        gain[r,j]=_gain(q[r,j],nextc,nextk,l,h)
    if not np.array_equal(c,codes(p,k))or not np.all(k.sum(1)==total):raise AssertionError('progressive exact prefix/budget parity')
    l,h=aggregate(lo,hi)
    return l,h,c,k

def rank(lo1,hi1,lo2,hi2):
    return (np.asarray(lo1)>hi2).astype(np.int8)-(np.asarray(lo2)>hi1).astype(np.int8)

def pack(code,allocation):
    c=np.asarray(code);k=np.asarray(allocation)
    if c.ndim!=1 or c.shape!=k.shape or c.dtype.kind not in 'iu'or k.dtype.kind not in 'iu' or (k<1).any()or(k>MAX_BITS).any()or (c<0).any()or(c>=np.left_shift(1,k.astype(np.int64))).any():raise ValueError('valid code and allocation')
    x=0
    for v,b in zip(c,k):x=(x<<int(b))|int(v)
    return x.to_bytes((int(k.sum())+7)//8,'big')

def unpack(data,allocation):
    k=np.asarray(allocation)
    if k.ndim!=1 or k.dtype.kind not in 'iu'or(k<1).any()or(k>MAX_BITS).any()or len(data)!=(int(k.sum())+7)//8:raise ValueError('precise payload and book')
    x=int.from_bytes(data,'big');out=np.empty(len(k),np.int64)
    for i in range(len(k)-1,-1,-1):
        b=int(k[i]);out[i]=x&((1<<b)-1);x>>=b
    if x:raise ValueError('nonzero unused payload bits')
    return out

"""Exact bounded scalar phase-channel geometry over the quadratic field Q(sqrt(2))."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import total_ordering
import math

@total_ordering
@dataclass(frozen=True)
class Q2:
    a:F=F(0)
    b:F=F(0)
    def __post_init__(self):
        object.__setattr__(self,'a',F(self.a));object.__setattr__(self,'b',F(self.b))
    def __add__(self,o):
        o=q(o);return Q2(self.a+o.a,self.b+o.b)
    __radd__=__add__
    def __neg__(self):return Q2(-self.a,-self.b)
    def __sub__(self,o):return self+-q(o)
    def __rsub__(self,o):return q(o)+-self
    def __mul__(self,o):
        o=q(o)
        if not o.b:return Q2(self.a*o.a,self.b*o.a)
        if not self.b:return Q2(self.a*o.a,self.a*o.b)
        return Q2(self.a*o.a+2*self.b*o.b,self.a*o.b+self.b*o.a)
    __rmul__=__mul__
    def __truediv__(self,o):
        o=q(o)
        if not o.b:return Q2(self.a/o.a,self.b/o.a)
        den=o.a*o.a-2*o.b*o.b
        if not den:raise ZeroDivisionError
        return self*Q2(o.a/den,-o.b/den)
    def sign(self):
        a,b=self.a,self.b
        if not a:return (b>0)-(b<0)
        if not b or (a>0)==(b>0):return (a>0)-(a<0)
        if a*a>2*b*b:return (a>0)-(a<0)
        return (b>0)-(b<0)
    def __lt__(self,o):
        o=q(o)
        if self.b==o.b:return self.a<o.a
        return Q2(self.a-o.a,self.b-o.b).sign()<0
    def __eq__(self,o):
        try:o=q(o)
        except (TypeError,ValueError):return False
        return self.a==o.a and self.b==o.b
    def __float__(self):return float(self.a)+float(self.b)*math.sqrt(2)
    def floor(self):
        # Integer bound by rational 1 < sqrt(2) < 2, exact bisection.
        if not self.b:return self.a.numerator//self.a.denominator
        l,h=sorted((self.a+self.b,self.a+2*self.b))
        lo=l.numerator//l.denominator;hi=h.numerator//h.denominator+1
        while hi-lo>1:
            mid=(hi+lo)//2
            if self<Q2(mid):hi=mid
            else:lo=mid
        return lo

def q(x):return x if isinstance(x,Q2)else Q2(x)
ZERO,ONE=Q2(0),Q2(1)
ROOT=Q2(0,1)

def validate(w,b):
    if not isinstance(b,int) or not 1<=b<=20 or not ZERO<w<=Q2(1024):raise ValueError('bounded positive frequency and bits')

def phase_code(x,w,b):
    w=q(w);x=q(x);validate(w,b)
    if not x.b and not w.b:
        y=x.a*w.a;return ((y-y//1)*(1<<b))//1
    y=x*w;y=y-y.floor();return (y*(1<<b)).floor()

def phase_union(code,w,b):
    w=q(w);validate(w,b);N=1<<b
    if not isinstance(code,int)or not 0<=code<N:raise ValueError('phase code')
    a=F(code,N);z=F(code+1,N)
    # Exact half-open quantizer; clipped domain endpoint included iff original
    # upper endpoint exceeds 1. This preserves singleton winding at x=1.
    r=[]
    for n in range(0,w.floor()+1):
        lo=max(ZERO,q(n+a)/w);raw=q(n+z)/w;hi=min(ONE,raw)
        closed=raw>ONE
        if lo<hi or (lo==hi and closed):r.append((lo,hi,closed))
    return tuple(merge(r))

def merge(intervals):
    out=[]
    for a,b,c in sorted(intervals):
        if out and a<=out[-1][1]:
            x,y,z=out[-1]
            if b>y:out[-1]=(x,b,c)
            elif b==y:out[-1]=(x,y,c or z)
        else:out.append((a,b,c))
    return out

def intersect(a,b):
    i=j=0;r=[]
    while i<len(a)and j<len(b):
        x,y,c=a[i];u,v,d=b[j]
        lo=max(x,u);hi=min(y,v)
        closed=(hi<y or c)and(hi<v or d)
        if lo<hi or (lo==hi and closed):r.append((lo,hi,closed))
        if y<v:i+=1
        else:j+=1
    return merge(r)

def contains(r,x):
    return any(a<=x and (x<b or (closed and x==b))for a,b,closed in r)

def encode(x,channels,*,guard=True):
    x=q(x)
    if guard and not ZERO<=x<=ONE:return None
    return tuple(phase_code(x,w,b)for w,b in channels)

def decode_full(codes,channels):
    if len(codes)!=len(channels)or not channels:raise ValueError('explicit matched channels')
    r=[(ZERO,ONE,True)]
    for c,(w,b)in zip(codes,channels):r=intersect(r,phase_union(c,w,b))
    return r

def _decode_rational(codes,channels):
    r=[(F(0),F(1),True)]
    for c,(w,b)in zip(codes,channels):
        validate(w,b);N=1<<b
        if not isinstance(c,int)or not 0<=c<N:raise ValueError('phase code')
        a,z=F(c,N),F(c+1,N);out=[]
        for lo,hi,closed in r:
            for n in range((lo*w.a)//1,(hi*w.a)//1+1):
                p=(n+a)/w.a;t=(n+z)/w.a
                left=max(lo,p);right=min(hi,t);inc=(right<hi or closed)and right<t
                if left<right or (left==right and inc):out.append((left,right,inc))
        r=merge(out)
    return [(Q2(a),Q2(b),c)for a,b,c in r]

def decode(codes,channels):
    """Streaming exact intersections: restrict winding enumeration to existing intervals."""
    if len(codes)!=len(channels)or not channels:raise ValueError('explicit matched channels')
    channels=tuple((q(w),b)for w,b in channels)
    if all(not w.b for w,b in channels):return _decode_rational(codes,channels)
    r=[(ZERO,ONE,True)]
    for c,(w,b)in zip(codes,channels):
        validate(w,b);N=1<<b
        if not isinstance(c,int)or not 0<=c<N:raise ValueError('phase code')
        a,z=F(c,N),F(c+1,N);out=[]
        for lo,hi,closed in r:
            for n in range((lo*w).floor(),(hi*w).floor()+1):
                p=q(n+a)/w;t=q(n+z)/w
                left=max(lo,p);right=min(hi,t)
                inc=(right<hi or closed)and right<t
                if left<right or (left==right and inc):out.append((left,right,inc))
        r=merge(out)
    return r

def direct_encode(x,b):
    validate(ONE,b);x=q(x)
    if not ZERO<=x<=ONE:return None
    return min((1<<b)-1,(x*(1<<b)).floor())

def direct_decode(c,b):
    validate(ONE,b)
    if not isinstance(c,int)or not 0<=c<1<<b:raise ValueError('scalar code')
    return [(Q2(F(c,1<<b)),Q2(F(c+1,1<<b)),c==(1<<b)-1)]

def modes(bits):
    if bits not in (8,12,16):raise ValueError('protocol bits')
    b=bits//2
    return {'single':((Q2(7),bits),),'commensurate':((Q2(7),b),(Q2(11),b)),
            'incommensurate':((Q2(7),b),(ROOT,b)),'close_frequency':((Q2(7),b),(Q2(7,1),b)),
            'mixed_radix':((ONE,b),(Q2(1<<b),b))}

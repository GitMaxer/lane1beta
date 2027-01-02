"""GEO12 bounded numeric winner certificate for exact-source chart coordinates.

This is not source authority, HKB admission, or a claim about unbounded C.
Fast vector intervals only screen. Issued certificates recompute exact binary
norm/dot arithmetic and scalar outward high-precision interval operations.
mpmath interval arithmetic is an optional detached research dependency.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib,math
import numpy as np
from .taxonomy_lineage_geometry import LineageGeometry,checked_prefix,WIDTHS

CODECS={'fp64':'<f8','fp32':'<f4','fp16':'<f2'}


def _hex(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def _vec(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=1 or not 1<=len(a)<=256 or not np.isfinite(a).all() or np.max(np.abs(a))>100.:raise ValueError('unsupported tangent code')
    return a


def _dyadic(a):
    # Float.as_integer_ratio is exact; denominator always a power of two.
    v=[float(x).as_integer_ratio() for x in a];e=max(d.bit_length()-1 for n,d in v);z=tuple(n<<(e-(d.bit_length()-1)) for n,d in v);return z,e


def _sqrt_dyadic_upper(n,e):
    if n==0:return 0.
    # Exact integer ceil sqrt with 64 extra dyadic bits; float conversion
    # rounded outwards, including tiny/subnormal values.
    q=n<<128;s=math.isqrt(q)
    if s*s<q:s+=1
    x=float(Fraction(s,1<<(e+64)));return float(np.nextafter(x,np.inf))


def norm_upper(x):
    a=_vec(x);z,e=_dyadic(a);return _sqrt_dyadic_upper(sum(v*v for v in z),e)


def difference_norm_upper(x,y):
    a=_vec(x);b=_vec(y)
    if a.shape!=b.shape:raise ValueError('different code width')
    aa,e=_dyadic(a);bb,f=_dyadic(b);g=max(e,f);z=[(u<<(g-e))-(v<<(g-f)) for u,v in zip(aa,bb)];return _sqrt_dyadic_upper(sum(v*v for v in z),g)


def rounding_cell_radius(code,codec):
    if codec not in CODECS:raise ValueError('unsupported codec')
    a=np.asarray(code,dtype=CODECS[codec])
    if a.ndim!=1 or len(a) not in WIDTHS or not np.isfinite(a).all():raise ValueError('invalid quantized code')
    if codec=='fp64':return 0. # explicit exact original source float64 transport, not unknown upstream error
    # Exact binary neighbor differences for fp16/32 in float64. Round-to-nearest
    # cell half-width; ties conservatively included. Refuse infinity neighbor.
    lo=np.nextafter(a,np.asarray(-np.inf,dtype=a.dtype)).astype(np.float64);hi=np.nextafter(a,np.asarray(np.inf,dtype=a.dtype)).astype(np.float64);v=a.astype(np.float64)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError('unbounded quantization cell')
    half=.5*np.maximum(v-lo,hi-v);return norm_upper(half)


def relative_noise_radius(observed,fraction):
    # Known input-relative error σ implies δ≤σ/(1−σ)||observed||.
    # Explicit outward 1e-12 margin for floating-point noise generation.
    if not np.isfinite(fraction) or not 0<=fraction<.5:raise ValueError('unsupported noise receipt')
    if fraction==0:return 0.
    eff=Fraction.from_float(float(fraction))+Fraction(1,10**12);v=eff/(1-eff)*Fraction.from_float(norm_upper(observed));return float(np.nextafter(float(v),np.inf))


def _prefix_digest(prefix,source_version):
    return hashlib.sha256(b'GEO12:source-prefix:v1\0'+source_version.encode()+b'\0'+';'.join(checked_prefix(prefix)).encode()).hexdigest()


@dataclass(frozen=True)
class PrecisionCode:
    """Immutable numeric transport with externally asserted source pins.

    Callers must verify the direct source prefix exists in their source. A
    self-created pin is not authority. Receiver must have expected full receipt
    digest through trusted transport. Exact chart/source pins are mandatory.
    """
    source_version:str
    prefix_digest:str
    chart_digest:str
    codec:str
    width:int
    payload:bytes

    def __post_init__(self):
        if not all(_hex(v) for v in (self.source_version,self.prefix_digest,self.chart_digest)) or self.codec not in CODECS or self.width not in WIDTHS or not isinstance(self.payload,bytes):raise ValueError('invalid transport')
        if len(self.payload)!=self.width*np.dtype(CODECS[self.codec]).itemsize:raise ValueError('invalid payload size')
        _vec(self.decode());rounding_cell_radius(self.raw(),self.codec)

    @classmethod
    def from_prefix(cls,model,prefix,source_version,codec):
        if not _hex(source_version) or codec not in CODECS:raise ValueError('unsupported source/codec')
        p=checked_prefix(prefix);code=model.encode(p);v=np.asarray(code,dtype=CODECS[codec])
        return cls(source_version,_prefix_digest(p,source_version),model.state_digest,codec,model.width,v.tobytes())

    def raw(self):return np.frombuffer(self.payload,dtype=CODECS[self.codec])
    def decode(self):return self.raw().astype(np.float64)
    def error_radius(self):return rounding_cell_radius(self.raw(),self.codec)

    @property
    def digest(self):
        h=hashlib.sha256(b'GEO12:precision-code:v1\0'+bytes.fromhex(self.source_version)+bytes.fromhex(self.prefix_digest)+bytes.fromhex(self.chart_digest)+self.codec.encode()+self.width.to_bytes(2,'little'));h.update(self.payload);return h.hexdigest()

    @property
    def logical_transport_bytes(self):return len(self.payload)+4*32+2+1 # 3 binary pins + externally expected digest, width + codec tag

    def verify_current(self,*,source_version,chart_digest,prefix_digest,expected_digest):
        if (self.source_version,self.chart_digest,self.prefix_digest,self.digest)!=(source_version,chart_digest,prefix_digest,expected_digest):raise ValueError('stale or changed precision receipt')
        return self.decode(),self.error_radius()


@dataclass(frozen=True)
class Screen:
    lower:np.ndarray
    upper:np.ndarray
    invalid:np.ndarray


def _screen_h(x,y,dx,dy):
    rx=np.linalg.norm(x,axis=1);ry=np.linalg.norm(y,axis=1);lx=np.maximum(rx-dx,0.);ly=np.maximum(ry-dy,0.);ux=rx+dx;uy=ry+dy;invalid=(ux>12.)|(uy>12.)
    p=np.divide(x,rx[:,None],out=np.zeros_like(x),where=rx[:,None]>0);q=np.divide(y,ry[:,None],out=np.zeros_like(y),where=ry[:,None]>0)
    theta=2*np.arcsin(np.clip(np.linalg.norm(p-q,axis=1)/2,0.,1.));ax=np.where(dx<rx,np.arcsin(np.clip(np.divide(dx,rx,out=np.ones_like(dx),where=rx>0),0.,1.)),np.pi);ay=np.where(dy<ry,np.arcsin(np.clip(np.divide(dy,ry,out=np.ones_like(dy),where=ry>0),0.,1.)),np.pi)
    tl=np.maximum(theta-ax-ay,0.);tu=np.minimum(theta+ax+ay,np.pi);mn=np.maximum(np.maximum(lx-uy,ly-ux),0.);mx=np.maximum(np.abs(lx-uy),np.abs(ux-ly))
    l=np.arccosh(np.maximum(1.,np.cosh(np.minimum(mn,12.))+np.sinh(np.minimum(lx,12.))*np.sinh(np.minimum(ly,12.))*(2*np.sin(tl/2)**2)));u=np.arccosh(np.maximum(1.,np.cosh(np.minimum(mx,12.))+np.sinh(np.minimum(ux,12.))*np.sinh(np.minimum(uy,12.))*(2*np.sin(tu/2)**2)))
    return l,u,invalid


def _screen_e(x,y,dx,dy,squared):
    z=np.linalg.norm(x-y,axis=1);d=dx+dy;l=np.maximum(z-d,0.);u=z+d
    return (l*l,u*u) if squared else (l,u)


def screen_bounds(model,left,right,left_error,right_error):
    x=np.asarray(left,dtype=np.float64);y=np.asarray(right,dtype=np.float64);dx=np.asarray(left_error,dtype=np.float64);dy=np.asarray(right_error,dtype=np.float64)
    if x.ndim!=2 or x.shape!=y.shape or x.shape[1]!=model.width or dx.shape!=(len(x),) or dy.shape!=dx.shape or any(not np.isfinite(v).all() for v in (x,y,dx,dy)) or np.any(dx<0) or np.any(dy<0) or np.max(np.abs(x))>100 or np.max(np.abs(y))>100 or np.max(dx)>100 or np.max(dy)>100:raise ValueError('unqualified code bounds')
    m=model.mode;s=model.metadata;invalid=np.zeros(len(x),dtype=bool)
    if m=='mixed_rotor_slots':
        h=model.width//2;l,u,invalid=_screen_h(x[:,:h],y[:,:h],dx,dy);le,ue=_screen_e(x[:,h:],y[:,h:],dx,dy,True);l=s[0]*l+s[1]*le;u=s[0]*u+s[1]*ue
    elif m.startswith('hyperbolic'):
        l,u,invalid=_screen_h(x,y,dx,dy);l*=s[0];u*=s[0]
    else:
        l,u=_screen_e(x,y,dx,dy,m!='euclidean_nested_rotor');l*=s[0];u*=s[0]
    # Screening margin, not an authority certificate. Exact interval stage
    # follows every screen pass. Unsupported radius yields no screen pass.
    margin=1e-10*(1+np.maximum(np.abs(l),np.abs(u)));l=np.maximum(l-margin,0.);u=u+margin;l[invalid]=0.;u[invalid]=np.inf
    return Screen(l,u,invalid)


@dataclass(frozen=True)
class ExactVector:
    integers:tuple
    exponent:int
    error:float

    @classmethod
    def build(cls,x,error):
        a=_vec(x)
        if not np.isfinite(error) or not 0<=error<=100:raise ValueError('unqualified L2 uncertainty')
        z,e=_dyadic(a);return cls(z,e,float(error))

    def dot(self,other):
        if len(self.integers)!=len(other.integers):raise ValueError('different exact vector width')
        return sum(a*b for a,b in zip(self.integers,other.integers)),self.exponent+other.exponent

    def difference_sq(self,other):
        g=max(self.exponent,other.exponent);z=[(a<<(g-self.exponent))-(b<<(g-other.exponent)) for a,b in zip(self.integers,other.integers)];return sum(v*v for v in z),2*g


class IntervalVerifier:
    """Isolated high precision interval context, exact dyadic vector arithmetic."""
    def __init__(self,dps=50):
        if dps<40:raise ValueError('insufficient interval precision')
        try:from mpmath.ctx_iv import MPIntervalContext
        except ImportError as ex:raise RuntimeError('GEO12 detached verifier needs mpmath==1.3.0') from ex
        self.iv=MPIntervalContext();self.iv.dps=dps;self.zero=self.iv.mpf(0);self.one=self.iv.mpf(1);self.two=self.iv.mpf(2);self.pi=self.iv.pi;self._prepared={};self._prepared_key_bytes=0;self.peak_prepared_entries=0;self.peak_prepared_key_bytes=0 # ephemeral only

    def _rat(self,n,e):return self.iv.mpf(n)/self.iv.mpf(2)**e

    def _norm(self,v):return self.iv.sqrt(self._rat(*v.dot(v)))

    def _interval(self,lo,hi):return self.iv.mpf([lo,hi])

    def _nonnegative(self,v):return self._interval(max(self.zero,v.a),max(self.zero,v.b))

    def _cosh(self,v):return (self.iv.exp(v)+self.iv.exp(-v))/self.two
    def _sinh(self,v):return self._nonnegative((self.iv.exp(v)-self.iv.exp(-v))/self.two)

    def _acos(self,v):
        v=self._interval(max(-self.one,v.a),min(self.one,v.b));return self.iv.atan2(self.iv.sqrt(self._nonnegative(self.one-v*v)),v)

    def _asin_pos(self,v):
        v=self._interval(max(self.zero,v.a),min(self.one,v.b));return self.iv.atan2(v,self.iv.sqrt(self._nonnegative(self.one-v*v)))

    def _acosh(self,v):
        v=self._interval(max(self.one,v.a),max(self.one,v.b));return self.iv.log(v+self.iv.sqrt(self._nonnegative(v*v-self.one)))

    def _radii(self,v):
        r=self._norm(v);e=self.iv.mpf(v.error);lo=max(self.zero,(r-e).a);hi=(r+e).b
        if hi>self.iv.mpf(12):raise ValueError('radius envelope outside chart domain')
        # Cone angular error alpha<=asin(delta/r). Use half chord
        # sin(alpha/2), stable algebraic form, avoiding trig interval cost.
        if e>=r.a:chord=self.one
        else:
            t=min(self.one,(e/r).b);root=self.iv.sqrt(self._nonnegative(self.one-t*t))
            chord=self.iv.sqrt(t*t/(self.two*(self.one+root))).b
        return r,lo,hi,chord,self._sinh(lo),self._sinh(hi)

    def _h_prepared(self,x,y,xr,yr):
        rx,lx,ux,ax,slx,sux=xr;ry,ly,uy,ay,sly,suy=yr
        # Half chord = sin(theta/2), so ordinary chord triangle inequality
        # gives a conservative angular enclosure (no inverse trig roundoff).
        if rx.a<=self.zero or ry.a<=self.zero:hl=self.zero;hu=self.one
        else:
            dot=self._rat(*x.dot(y));co=dot/(rx*ry);cl=max(-self.one,co.a);cu=min(self.one,co.b)
            if cl>cu:raise ValueError('invalid angular interval')
            h=self.iv.sqrt(self._nonnegative((self.one-self._interval(cl,cu))/self.two))
            hl=max(self.zero,(h.a-ax-ay).a);hu=min(self.one,(h.b+ax+ay).b)
        mn=max(self.zero,(lx-uy).a,(ly-ux).a);mx=max(abs(lx-uy).b,abs(ux-ly).b)
        al=(self.two*hl*hl).a;au=(self.two*hu*hu).b
        zlo=(self._cosh(mn)+slx*sly*max(self.zero,al)).a
        zhi=(self._cosh(mx)+sux*suy*au).b
        return self._interval(max(self.zero,self._acosh(zlo).a),self._acosh(zhi).b)

    def _h(self,x,y):return self._h_prepared(x,y,self._radii(x),self._radii(y))

    def _e(self,x,y,squared):
        r=self.iv.sqrt(self._rat(*x.difference_sq(y)));e=self.iv.mpf(x.error)+self.iv.mpf(y.error);l=max(self.zero,(r-e).a);u=(r+e).b;v=self._interval(l,u);return v*v if squared else v

    def _prepare(self,a,error,hyperbolic):
        key=(a.tobytes(),float(error),bool(hyperbolic));v=self._prepared.get(key)
        if v is None:
            v=ExactVector.build(a,error);v=(v,self._radii(v) if hyperbolic else None)
            # Bound and clear temporary preparation within this verifier only.
            if len(self._prepared)>=8192:self.clear()
            self._prepared[key]=v;self._prepared_key_bytes+=len(key[0])+9;self.peak_prepared_entries=max(self.peak_prepared_entries,len(self._prepared));self.peak_prepared_key_bytes=max(self.peak_prepared_key_bytes,self._prepared_key_bytes)
        return v

    def clear(self):self._prepared.clear();self._prepared_key_bytes=0

    def distance_bound(self,model,left,right,left_error,right_error):
        """Outward interval for true score under declared tangent L2 radii."""
        a=_vec(left);b=_vec(right)
        if a.shape!=(model.width,) or b.shape!=a.shape:raise ValueError('incompatible chart codes')
        # L2 error for each factor bounded by whole-code L2 error, conservatively.
        m=model.mode;s=model.metadata
        if m=='mixed_rotor_slots':
            h=model.width//2;x,xr=self._prepare(a[:h],left_error,True);y,yr=self._prepare(b[:h],right_error,True);p,_=self._prepare(a[h:],left_error,False);q,_=self._prepare(b[h:],right_error,False);z=self.iv.mpf(float(s[0]))*self._h_prepared(x,y,xr,yr)+self.iv.mpf(float(s[1]))*self._e(p,q,True)
        else:
            hyp=m.startswith('hyperbolic');x,xr=self._prepare(a,left_error,hyp);y,yr=self._prepare(b,right_error,hyp)
            z=self.iv.mpf(float(s[0]))*(self._h_prepared(x,y,xr,yr) if hyp else self._e(x,y,m!='euclidean_nested_rotor'))
        lo=max(0.,float(np.nextafter(float(z.a),-np.inf)));hi=float(np.nextafter(float(z.b),np.inf))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi<lo:raise ValueError('failed outward interval')
        return lo,hi


def screen_winner(lower,upper):
    if len(lower)<2 or np.any(~np.isfinite(upper)):return None
    i=int(np.argmin(upper));return i if upper[i]<np.min(np.delete(lower,i)) else None


def certify_supplied_list(model,query,candidates,query_error,candidate_errors,*,verifier=None):
    q=_vec(query);c=np.asarray(candidates,dtype=np.float64);e=np.asarray(candidate_errors,dtype=np.float64)
    if c.ndim!=2 or c.shape[1:]!=(model.width,) or q.shape!=(model.width,) or len(c)<2 or e.shape!=(len(c),):raise ValueError('invalid supplied candidate list')
    s=screen_bounds(model,np.repeat(q[None,:],len(c),axis=0),c,np.full(len(c),query_error),e);candidate=screen_winner(s.lower,s.upper)
    if candidate is None:return None,False,None
    iv=verifier or IntervalVerifier();bounds=[]
    try:
        for p,r in zip(c,e):bounds.append(iv.distance_bound(model,q,p,query_error,float(r)))
    except ValueError:return None,True,None
    b=np.asarray(bounds);j=screen_winner(b[:,0],b[:,1]);return (j if j==candidate else None),True,b


@dataclass(frozen=True)
class ReceiptRanking:
    source_version:str
    chart_digest:str
    query_digest:str
    candidate_digests:tuple
    winner_index:int|None
    screen_passed:bool
    numeric_bounds:tuple|None

    @property
    def status(self):return 'CERTIFIED_NUMERIC_WINNER' if self.winner_index is not None else 'ABSTAIN_RE_READ'


def certify_pinned_receipts(model,query,candidates,*,expected_source_version,expected_prefix_digests,expected_receipt_digests,verifier=None):
    """Optional source transport seam: caller's verified exact pins required.

    Order of expected pins is query first, then supplied candidate order.
    Mixed codecs allowed, each receiver error derived from immutable bytes.
    This validates transport against caller pins; HKB must independently
    authorize identities/facts, and the result is only numeric stability.
    """
    candidates=tuple(candidates);records=(query,*candidates);prefixes=tuple(expected_prefix_digests);digests=tuple(expected_receipt_digests)
    if len(candidates)<2 or len(prefixes)!=len(records) or len(digests)!=len(records) or not all(isinstance(r,PrecisionCode) for r in records):raise ValueError('incomplete pinned receipt list')
    if not _hex(expected_source_version) or not all(_hex(v) for v in prefixes+digests):raise ValueError('invalid expected source pins')
    decoded=[];errors=[]
    chart=model.state_digest
    for r,p,d in zip(records,prefixes,digests):
        x,e=r.verify_current(source_version=expected_source_version,chart_digest=chart,prefix_digest=p,expected_digest=d);decoded.append(x);errors.append(e)
    j,screen,b=certify_supplied_list(model,decoded[0],np.stack(decoded[1:]),errors[0],np.asarray(errors[1:]),verifier=verifier)
    return ReceiptRanking(expected_source_version,chart,digests[0],digests[1:],j,screen,None if b is None else tuple((float(x),float(y)) for x,y in b))

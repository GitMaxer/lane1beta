"""FIT-only bounded simplex codebooks, exact convex-cell support and ball geometry."""
from __future__ import annotations
from dataclasses import dataclass,field
from fractions import Fraction as F
import hashlib,struct
import numpy as np

DIRECTIONS=((1,0),(0,1),(1,1),(1,-1),(2,1),(1,2),(2,-1),(1,-2))
ROOT=((F(0),F(0)),(F(1),F(0)),(F(0),F(1)))
DEN=4096
MAX_DEPTH=24
FALLBACK=255


def frac(x):return F(float(x))

def dot2(v,n):return v[0]*n[0]+v[1]*n[1]

def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def area2(poly):return sum(a[0]*b[1]-a[1]*b[0]for a,b in zip(poly,poly[1:]+poly[:1]))

def bary(v):return (v[0],v[1],1-v[0]-v[1])

def dist2(a,b):return sum((x-y)**2 for x,y in zip(a,b))


def clean(poly):
    out=[]
    for p in poly:
        if not out or p!=out[-1]:out.append(p)
    if len(out)>1 and out[0]==out[-1]:out.pop()
    changed=True
    while changed and len(out)>3:
        changed=False
        for i in range(len(out)):
            if cross(out[i-1],out[i],out[(i+1)%len(out)])==0:
                out.pop(i);changed=True;break
    out=tuple(out)
    if len(out)<3 or area2(out)<=0:raise ValueError("nonempty positive convex cell required")
    return out


def clip(poly,n,t,left):
    sign=1 if left else -1
    out=[];p=poly[-1];sp=sign*(dot2(p,n)-t)
    for q in poly:
        sq=sign*(dot2(q,n)-t)
        if (sp<=0)!=(sq<=0):
            u=sp/(sp-sq)
            out.append((p[0]+u*(q[0]-p[0]),p[1]+u*(q[1]-p[1])))
        if sq<=0:out.append(q)
        p=q;sp=sq
    return clean(out)


def split(poly,direction,threshold):
    if not 0<=direction<len(DIRECTIONS):raise ValueError("bounded cut normal")
    n=DIRECTIONS[direction];vals=[dot2(p,n)for p in poly]
    if not min(vals)<threshold<max(vals):raise ValueError("cut must intersect interior")
    return clip(poly,n,threshold,True),clip(poly,n,threshold,False)


def default_cut(poly):
    best=None
    for i,n in enumerate(DIRECTIONS):
        p=[dot2(v,n)for v in poly];lo,hi=min(p),max(p)
        dual=F(2*(n[0]**2-n[0]*n[1]+n[1]**2),3)
        score=(hi-lo)**2/dual
        if best is None or score>best[0]:best=(score,i,(lo+hi)/2)
    if best is None or best[0]<=0:raise ValueError("degenerate polygon")
    return best[1],best[2]


def contains(poly,p):
    return all(cross(a,b,p)>=0 for a,b in zip(poly,poly[1:]+poly[:1]))


def diameter2(poly):
    v=[bary(x)for x in poly]
    return max(dist2(a,b)for a in v for b in v)


def normalized_point(row):
    a=np.asarray(row,float)
    if a.shape!=(3,)or not np.isfinite(a).all()or (a<0).any()or(a>1).any()or abs(float(a.sum())-1)>1e-10:raise ValueError("admitted observed simplex")
    p=tuple(frac(x)for x in a);s=sum(p)
    if abs(s-1)>F(2,10**10)or s<=0:raise ValueError("exact simplex admission band")
    return p[0]/s,p[1]/s


@dataclass(frozen=True)
class Codebook:
    facets:int
    learned_depth:int
    table:bytes

    def __post_init__(self):
        if type(self.facets)is not int or not 1<=self.facets<=64 or type(self.learned_depth)is not int or not 0<=self.learned_depth<=3:raise ValueError("bounded prefix")
        if type(self.table)is not bytes or len(self.table)!=self.facets*((1<<self.learned_depth)-1)*3:raise ValueError("canonical prefix table")
        def verify(poly,facet,depth,node):
            if depth==self.learned_depth:return
            d,t=self.cut(poly,facet,depth,node);a,b=split(poly,d,t)
            verify(a,facet,depth+1,node*2+1);verify(b,facet,depth+1,node*2+2)
        for f in range(self.facets):verify(ROOT,f,0,0)

    @property
    def encoded(self):return bytes((self.facets,self.learned_depth))+self.table

    @property
    def nbytes(self):return len(self.encoded)

    @property
    def digest(self):return hashlib.sha256(b'GEO29:bounded-prefix:v1\0'+self.encoded).hexdigest()

    @property
    def learned_count(self):
        return sum(self.table[i]!=FALLBACK for i in range(0,len(self.table),3))

    def cut(self,poly,facet,depth,node):
        if not 0<=facet<self.facets or depth<0 or node<0:raise ValueError("cut path")
        if depth>=self.learned_depth:return default_cut(poly)
        nodes=(1<<self.learned_depth)-1
        if node>=nodes:raise ValueError("prefix node")
        off=(facet*nodes+node)*3
        d,k=struct.unpack_from('<Bh',self.table,off)
        if d==FALLBACK:
            if k!=0:raise ValueError("noncanonical fallback")
            return default_cut(poly)
        if d>=len(DIRECTIONS):raise ValueError("invalid code normal")
        return d,F(k,DEN)


def fit_codebook(points,learned_depth):
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[2]!=3 or not 1<=p.shape[1]<=64 or not len(p)or learned_depth not in (0,1,2,3):raise ValueError("FIT simplex inventory")
    facets=p.shape[1];nodes=(1<<learned_depth)-1
    table=bytearray(struct.pack('<Bh',FALLBACK,0)*(facets*nodes))
    for facet in range(facets):
        data=[normalized_point(r[facet])for r in p]
        def rec(poly,rows,depth,node):
            if depth==learned_depth:return
            d,t=default_cut(poly);a,b=split(poly,d,t)
            def partition(direction,threshold):
                n=DIRECTIONS[direction];left=[];right=[]
                for x in rows:(left if dot2(x,n)<=threshold else right).append(x)
                return left,right
            L,R=partition(d,t)
            def cost(left,right,a,b):
                return len(left)*float(diameter2(a))+len(right)*float(diameter2(b))
            best=(cost(L,R,a,b),d,t,a,b,L,R,None)
            if len(rows)>=8:
                for direction,n in enumerate(DIRECTIONS):
                    v=np.array([float(dot2(x,n))for x in rows]);qs=np.quantile(v,[.25,.5,.75])
                    for k in sorted(set(int(round(float(s)*DEN))for s in qs)):
                        if not -32768<=k<=32767:continue
                        threshold=F(k,DEN);vals=[dot2(x,n)for x in poly]
                        if not min(vals)<threshold<max(vals):continue
                        l,r=partition(direction,threshold)
                        if min(len(l),len(r))<4:continue
                        aa,bb=split(poly,direction,threshold);s=cost(l,r,aa,bb)
                        if s<best[0]-1e-12:best=(s,direction,threshold,aa,bb,l,r,k)
            _,d,t,a,b,L,R,k=best
            if k is not None:struct.pack_into('<Bh',table,(facet*nodes+node)*3,d,k)
            rec(a,L,depth+1,node*2+1);rec(b,R,depth+1,node*2+2)
        rec(ROOT,data,0,0)
    return Codebook(facets,int(learned_depth),bytes(table))


@dataclass(frozen=True)
class Envelope:
    depths:tuple
    codes:tuple
    book_digest:str

    def __post_init__(self):
        if type(self.depths)is not tuple or type(self.codes)is not tuple or not 1<=len(self.depths)==len(self.codes)<=64:raise ValueError("bounded code inventory")
        if any(type(d)is not int or not 0<=d<=MAX_DEPTH or type(c)is not int or not 0<=c<(1<<d) for d,c in zip(self.depths,self.codes)):raise ValueError("canonical binary cell code")
        if not isinstance(self.book_digest,str)or len(self.book_digest)!=64 or any(c not in '0123456789abcdef'for c in self.book_digest):raise ValueError("codebook pin")

    @property
    def logical_bits(self):return sum(self.depths)


def encode(point,depths,book):
    p=np.asarray(point,float);k=np.asarray(depths)
    if p.shape!=(book.facets,3)or k.shape!=(book.facets,)or k.dtype.kind not in 'iu' or np.any(k<0)or np.any(k>MAX_DEPTH):raise ValueError("bounded source facet code")
    codes=[]
    for i,(r,d)in enumerate(zip(p,k)):
        if np.isnan(r).all():
            if d:raise ValueError("missing facet cannot be encoded")
            codes.append(0);continue
        q=normalized_point(r);poly=ROOT;node=0;code=0
        for depth in range(int(d)):
            normal,t=book.cut(poly,i,depth,node);bit=int(dot2(q,DIRECTIONS[normal])>t)
            poly=split(poly,normal,t)[bit];code=code*2+bit;node=node*2+1+bit
        if not contains(poly,q):raise AssertionError("exact observed normalized point outside coded cell")
        codes.append(code)
    return Envelope(tuple(map(int,k)),tuple(codes),book.digest)


def decode(env,book):
    if env.book_digest!=book.digest or len(env.depths)!=book.facets:raise ValueError("stale/foreign codebook")
    cells=[]
    for i,(d,c)in enumerate(zip(env.depths,env.codes)):
        poly=ROOT;node=0
        for depth in range(d):
            normal,t=book.cut(poly,i,depth,node);bit=(c>>(d-depth-1))&1
            poly=split(poly,normal,t)[bit];node=node*2+1+bit
        cells.append(poly)
    return tuple(cells)


def ball_extrema(poly,c):
    verts=[bary(v)for v in poly];upper=max(dist2(v,c)for v in verts)
    # Exact orthogonal projection to the simplex affine plane, and exact
    # edge-segment minima if outside. No proposed point escapes this method.
    s=(sum(c)-1)/3;plane=tuple(x-s for x in c)
    if contains(poly,plane[:2]):return dist2(plane,c),upper
    best=upper
    for a,b in zip(verts,verts[1:]+verts[:1]):
        d=tuple(y-x for x,y in zip(a,b));den=sum(x*x for x in d)
        u=max(F(0),min(F(1),sum((z-x)*v for z,x,v in zip(c,a,d))/den))
        q=tuple(x+u*v for x,v in zip(a,d));best=min(best,dist2(q,c))
    return best,upper


@dataclass(frozen=True)
class ExactDecision:
    state:int
    logical_bits:int
    linear_lower:tuple
    linear_upper:tuple
    ball_lower:tuple
    ball_upper:tuple
    execution_permitted:bool=field(default=False,init=False)


class PreparedBounds:
    """Exact rational extrema; outward guarded floats, source-only domains."""
    def __init__(self,A,lo,hi,centers,radii,basis,tolerance=1e-10):
        A=np.asarray(A,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float);c=np.asarray(centers,float);r=np.asarray(radii,float);B=np.asarray(basis,float)
        if A.ndim!=2 or A.shape[1]%2 or A.shape[1]<2 or A.shape[1]>128 or not 1<=len(A)<=16 or lo.shape!=(len(A),)or hi.shape!=lo.shape or np.any(lo>hi)or B.shape!=(3,2)or c.ndim!=3 or c.shape[1:]!=(A.shape[1]//2,3)or r.shape!=(len(c),)or not 1<=len(c)<=16:raise ValueError("bounded compatible geometry")
        if not all(np.isfinite(v).all()for v in (A,lo,hi,c,r,B))or max(abs(A).max(),abs(lo).max(),abs(hi).max())>1e6 or np.any(c<0)or np.any(c>1)or not np.allclose(c.sum(-1),1,rtol=0,atol=1e-10)or np.any(r<0)or np.any(r>1e9)or not 0<=tolerance<=1e-4:raise ValueError("bounded numerical operands")
        self.facets=A.shape[1]//2
        af=A.reshape(len(A),self.facets,2)
        BF=[[frac(v)for v in row]for row in B]
        self.coef=tuple(tuple(tuple(sum(frac(x)*y for x,y in zip(row,b))for b in BF)for row in aa)for aa in af)
        self.lo=tuple(map(frac,lo));self.hi=tuple(map(frac,hi));self.centers=tuple(tuple(tuple(map(frac,v))for v in row)for row in c);self.radii=tuple(map(frac,r))
        scale=np.maximum(1.,np.max(np.abs(af)@np.abs(B).T,axis=-1).sum(-1)+np.maximum(abs(lo),abs(hi)))
        # Admission |p-sum-normalized p| <=2e-10 component; 3 coordinates
        # per facet, term <=6e-10 absolute coefficient max. Ball perturbation
        # <=6*2e-10+3*(2e-10)^2≈1.2e-9/facet. Use larger
        # than both source perturb and stock comparison tolerance.
        lp=(tolerance+8e-10+1024*np.finfo(float).eps)*scale
        bp=(tolerance+8e-10+1024*np.finfo(float).eps)*np.maximum(1.,r+4*self.facets)
        self.lpad=tuple(frac(np.nextafter(x,np.inf))for x in lp);self.bpad=tuple(frac(np.nextafter(x,np.inf))for x in bp)

    def evaluate(self,cells,bits):
        if len(cells)!=self.facets:raise ValueError("cell count")
        verts=[tuple(bary(v)for v in poly)for poly in cells]
        ll=[];lu=[];bl=[];bu=[]
        for row,lo,hi,pad in zip(self.coef,self.lo,self.hi,self.lpad):
            mn=F(0);mx=F(0)
            for coef,v in zip(row,verts):
                vals=[sum(a*b for a,b in zip(coef,p))for p in v];mn+=min(vals);mx+=max(vals)
            ll.extend([mn-hi-pad,lo-mx-pad]);lu.extend([mx-hi+pad,lo-mn+pad])
        for row,r,pad in zip(self.centers,self.radii,self.bpad):
            lo=F(0);hi=F(0)
            for poly,c in zip(cells,row):
                a,b=ball_extrema(poly,c);lo+=a;hi+=b
            bl.append(lo-r-pad);bu.append(hi-r+pad)
        # Exact rational sign after conservative guards. Outward conversion
        # for diagnostic intervals; no inferred candidate point returned.
        state=-1 if any(v>0 for v in ll+bl)else 1 if all(v<0 for v in lu+bu)else 0
        down=lambda vals:tuple(float(np.nextafter(float(v),-np.inf))for v in vals)
        up=lambda vals:tuple(float(np.nextafter(float(v),np.inf))for v in vals)
        return ExactDecision(state,int(bits),down(ll),up(lu),down(bl),up(bu))



def triangle_cells(vertices):
    """Exact dyadic vertices from G73, ordered convex hull (3 vertices)."""
    out=[]
    for v in np.asarray(vertices,float):
        p=tuple((frac(q[0]),frac(q[1]))for q in v)
        if area2(p)<0:p=tuple(reversed(p))
        out.append(clean(p))
    return tuple(out)

"""Conservative conjunction decisions via shared-source affine support.

Explicit C y <= t on concatenated target-chart coordinates. A nonnegative
combination of violated inequalities proves no source point can satisfy all.
A bounded deterministic dyadic certificate bank is incomplete by design.
Neither conclusion establishes truth of unobserved target facts.
"""
from dataclasses import dataclass,field
from fractions import Fraction
from itertools import combinations
import numpy as np
from .triangle_transport import AffineImage,joint_image,support_bounds,exact_support_oracle

@dataclass(frozen=True)
class ConstraintBank:
    directions:np.ndarray
    thresholds:np.ndarray
    weights:tuple[tuple[int,...],...]
    input_rows:int
    denominator:int=8

def constraint_bank(C,t):
    C=np.array(C,dtype='<f8',copy=True);t=np.array(t,dtype='<f8',copy=True)
    if C.ndim!=2 or not 1<=len(C)<=8 or C.shape[1]<2 or C.shape[1]>128 or t.shape!=(len(C),)or not np.isfinite(C).all()or not np.isfinite(t).all()or max(np.max(abs(C)),np.max(abs(t)))>1e10:raise ValueError('bounded explicit linear constraints')
    # Dyadic nonnegative coefficient bank. Float combination rounding
    # is covered separately by direction_error_pad; exact rational
    # support audit verifies selected certificates independently.
    W=[]
    for i in range(len(C)):
        w=[0]*len(C);w[i]=8;W.append(tuple(w))
    for i,j in combinations(range(len(C)),2):
        for k in range(1,8):
            w=[0]*len(C);w[i]=k;w[j]=8-k;W.append(tuple(w))
    if len(C)>2: # all-term equal positive integer certificate
        w=tuple([1]*(len(C)-1)+[9-len(C)]);W.append(w)
    D=np.asarray(W,float)/8@C;T=np.asarray(W,float)/8@t
    D=np.frombuffer(D.astype('<f8').tobytes(),dtype='<f8').reshape(D.shape);T=np.frombuffer(T.astype('<f8').tobytes(),dtype='<f8')
    return ConstraintBank(D,T,tuple(W),len(C))

def direction_error_pad(C,t,bank,abs_output_max):
    C=np.asarray(C,float);t=np.asarray(t,float);amax=np.asarray(abs_output_max,float)
    if amax.shape!=(C.shape[1],)or not np.isfinite(amax).all()or np.any(amax<0):raise ValueError('explicit finite output bounds')
    # 8-term dyadic combination + final residual; broad rounding guard
    # scales with represented output magnitudes and original directions.
    M=np.asarray(bank.weights,float)/bank.denominator
    mag=(M@abs(C))@amax+M@abs(t)
    return 256*np.finfo(float).eps*np.maximum(1.,mag)

@dataclass(frozen=True)
class ConstraintDecision:
    status:str
    certificate:tuple[int,...]=()
    margin:float=0.
    execution_permitted:bool=field(default=False,init=False)

def decide_bounds(lo,hi,C,t,bank,abs_output_max):
    lo=np.asarray(lo,float);hi=np.asarray(hi,float)
    C=np.asarray(C,float);t=np.asarray(t,float)
    if type(bank)is not ConstraintBank or bank.denominator!=8 or bank.input_rows!=len(C):raise ValueError('explicit constraint bank')
    W=np.asarray(bank.weights)
    if W.ndim!=2 or W.shape[1]!=len(C)or W.dtype.kind not in 'iu' or np.any(W<0)or np.any(W.sum(1)!=8)or not np.array_equal(W[:len(C)],8*np.eye(len(C))):raise ValueError('nonnegative certificate bank')
    if not np.array_equal(W/8@C,bank.directions)or not np.array_equal(W/8@t,bank.thresholds):raise ValueError('constraint/combination mismatch')
    if lo.shape!=bank.thresholds.shape or hi.shape!=lo.shape or not np.isfinite(lo).all()or not np.isfinite(hi).all()or np.any(lo>hi):raise ValueError('valid support bounds')
    pad=direction_error_pad(C,t,bank,abs_output_max)
    L=np.nextafter(lo-bank.thresholds-pad,-np.inf);H=np.nextafter(hi-bank.thresholds+pad,np.inf)
    if np.all(H[:bank.input_rows]<=0):return ConstraintDecision('all_satisfy',margin=float(-np.max(H[:bank.input_rows])))
    i=int(np.argmax(L))
    if L[i]>0:return ConstraintDecision('none_satisfy',bank.weights[i],float(L[i]))
    return ConstraintDecision('unresolved')

def decide_images(images,C,t,*,rational_audit=False):
    bank=constraint_bank(C,t);img=joint_image(images);U=bank.directions
    # Model output magnitude from exact pointwise support in every axis.
    axes=support_bounds(img,np.eye(len(img.translation)));amax=np.maximum(abs(np.asarray(axes.lower)),abs(np.asarray(axes.upper)))
    j=support_bounds(img,U);ilo=np.zeros(len(U));ihi=np.zeros(len(U));offset=0
    axislo=np.zeros(len(img.translation));axishi=axislo.copy()
    for im in images:
        d=len(im.translation);z=support_bounds(im,U[:,offset:offset+d]);ilo+=z.lower;ihi+=z.upper
        a=support_bounds(im,np.eye(d));axislo[offset:offset+d]=a.lower;axishi[offset:offset+d]=a.upper;offset+=d
    # Outward rounding for independent sum of chart supports.
    eps=256*np.finfo(float).eps*np.maximum(1.,abs(U)@amax)
    ilo=np.nextafter(ilo-eps,-np.inf);ihi=np.nextafter(ihi+eps,np.inf)
    blo=np.maximum(U,0)@axislo+np.minimum(U,0)@axishi-eps;bhi=np.maximum(U,0)@axishi+np.minimum(U,0)@axislo+eps
    methods={'joint':decide_bounds(j.lower,j.upper,C,t,bank,amax),'independent_chart':decide_bounds(ilo,ihi,C,t,bank,amax),'independent_interval':decide_bounds(blo,bhi,C,t,bank,amax)}
    if rational_audit and methods['joint'].status=='none_satisfy':
        # Independently compute exact combined constraint in rational
        # arithmetic, including subtraction of exact threshold.
        result=methods['joint'];w=tuple(Fraction(v,bank.denominator)for v in result.certificate)
        cc=[sum(v*Fraction.from_float(float(a))for v,a in zip(w,col,strict=True))for col in np.asarray(C).T]
        tt=sum(v*Fraction.from_float(float(a))for v,a in zip(w,t,strict=True))
        # exact support oracle accepts Fraction but internally casts float;
        # use represented rational constants directly for the combined map.
        A=[[Fraction.from_float(float(v))for v in row]for row in img.matrix];b=[Fraction.from_float(float(v))for v in img.translation]
        a=[sum(v*z for v,z in zip(row,cc,strict=True))for row in A];l=sum(v*z for v,z in zip(b,cc,strict=True))-tt
        for f,verts in enumerate(img.source.vertices):
            l+=min(sum(Fraction.from_float(float(v))*a[2*f+j]for j,v in enumerate(row))for row in verts)
        if l<=0:raise ArithmeticError('rational certificate false')
    return methods

@dataclass(frozen=True)
class LPCertificate:
    status:str
    weights:tuple[int,...]=()
    denominator:int=1<<20
    lower_bound:float=0.
    solver_objective:float|None=None
    execution_permitted:bool=field(default=False,init=False)

def lp_none_certificate(images,C,t,*,common_source=True):
    """Optional minimax LP proposes a dual weight vector; only exact rational
    positive lower support authorizes the numerical NONE decision.
    Floating solver failure/feasible result is explicitly unresolved.
    Independent mode treats multiple source cells as separate variables,
    same component geometry, for a strong same-budget comparison.
    """
    from scipy.optimize import linprog
    joint=joint_image(images) # exact source object in both comparison modes
    constraint_bank(C,t);C=np.asarray(C,float);t=np.asarray(t,float)
    if type(common_source)is not bool:raise ValueError('explicit comparison mode')
    # Each source facet contributes a convex combination of vertices.
    blocks=[];offset=0
    if common_source:
        pairs=((joint,C),)
    else:
        pairs=[]
        for img in images:
            d=len(img.translation);pairs.append((img,C[:,offset:offset+d]));offset+=d
    bias=np.zeros(len(C))
    for img,U in pairs:
        bias+=U@img.translation;M=img.matrix@U.T;F=len(img.source.depths)
        for k,V in enumerate(img.source.vertices):
            blocks.append(V@M[2*k:2*k+2])
    n=sum(len(v)for v in blocks);A=np.column_stack((np.concatenate(blocks,axis=0).T,-np.ones(len(C))));E=np.zeros((len(blocks),n+1));off=0
    for i,b in enumerate(blocks):E[i,off:off+len(b)]=1;off+=len(b)
    result=linprog(np.r_[np.zeros(n),1.],A_ub=A,b_ub=t-bias,A_eq=E,b_eq=np.ones(len(blocks)),bounds=[(0,None)]*n+[(None,None)],method='highs')
    if not result.success or result.fun<=0:return LPCertificate('unresolved',solver_objective=float(result.fun)if result.success else None)
    w=np.maximum(0.,-np.asarray(result.ineqlin.marginals,float));total=w.sum()
    if not np.isfinite(total)or total<=0:return LPCertificate('unresolved',solver_objective=float(result.fun))
    den=1<<20;scaled=w/total*den;ints=np.floor(scaled).astype(int);left=den-int(ints.sum());order=np.argsort(-(scaled-ints),kind='stable')
    if not 0<=left<=len(ints):return LPCertificate('unresolved',solver_objective=float(result.fun))
    ints[order[:left]]+=1;ws=tuple(Fraction(int(v),den)for v in ints);threshold=sum(v*Fraction.from_float(float(z))for v,z in zip(ws,t,strict=True));lower=-threshold
    for img,U in pairs:
        d=tuple(sum(v*Fraction.from_float(float(z))for v,z in zip(ws,col,strict=True))for col in U.T)
        a=tuple(sum(Fraction.from_float(float(v))*z for v,z in zip(row,d,strict=True))for row in img.matrix)
        lower+=sum(Fraction.from_float(float(v))*z for v,z in zip(img.translation,d,strict=True))
        for f,V in enumerate(img.source.vertices):
            lower+=min(sum(Fraction.from_float(float(v))*a[2*f+j]for j,v in enumerate(row))for row in V)
    if lower<=0:return LPCertificate('unresolved',solver_objective=float(result.fun))
    bound=float(lower);bound=np.nextafter(bound,-np.inf)
    if bound<=0:return LPCertificate('unresolved',solver_objective=float(result.fun))
    return LPCertificate('none_satisfy',tuple(map(int,ints)),den,bound,float(result.fun))

def decide_images_many(images,tasks):
    """One numerical shared-source pullback for multiple explicit conjunctions.
    Reuses source axes/image support; no persistent source authority."""
    if type(tasks)is not tuple or not tasks:raise ValueError('explicit bounded task tuple')
    banks=tuple(constraint_bank(C,t)for C,t in tasks);U=np.vstack(tuple(b.directions for b in banks))
    if len(U)>512:raise ValueError('bounded batched certificate directions')
    joint=joint_image(images);axes=support_bounds(joint,np.eye(len(joint.translation)));amax=np.maximum(abs(np.asarray(axes.lower)),abs(np.asarray(axes.upper)))
    j=support_bounds(joint,U);jl,jh=np.asarray(j.lower),np.asarray(j.upper);ilo=np.zeros(len(U));ihi=np.zeros(len(U));offset=0
    al=np.empty(len(joint.translation));ah=np.empty(len(joint.translation))
    for im in images:
        d=len(im.translation);z=support_bounds(im,U[:,offset:offset+d]);ilo+=z.lower;ihi+=z.upper;a=support_bounds(im,np.eye(d));al[offset:offset+d]=a.lower;ah[offset:offset+d]=a.upper;offset+=d
    eps=256*np.finfo(float).eps*np.maximum(1.,abs(U)@amax)
    ilo=np.nextafter(ilo-eps,-np.inf);ihi=np.nextafter(ihi+eps,np.inf)
    blo=np.maximum(U,0)@al+np.minimum(U,0)@ah-eps;bhi=np.maximum(U,0)@ah+np.minimum(U,0)@al+eps
    out=[];pos=0
    for (C,t),b in zip(tasks,banks,strict=True):
        sl=slice(pos,pos+len(b.weights));pos=sl.stop
        out.append(dict(joint=decide_bounds(jl[sl],jh[sl],C,t,b,amax),independent_chart=decide_bounds(ilo[sl],ihi[sl],C,t,b,amax),independent_interval=decide_bounds(blo[sl],bhi[sl],C,t,b,amax)))
    return tuple(out)

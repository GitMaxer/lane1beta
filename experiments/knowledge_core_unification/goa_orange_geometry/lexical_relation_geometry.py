"""Detached inductive metric scoring on explicit direct typed relation pairs.

No entity table in trained state, graph traversal, HKB authority, or new fact.
Every mode stores the same dense folded lexical projection, query bias and
scalar curvature. Tangent-coordinate cap is explicit, never a hidden repair.
"""
from dataclasses import dataclass
import hashlib
import numpy as np

INPUT_DIM=128
OUTPUT_DIMS=(16,64)
GEOMETRY_MODES=('hyperbolic_1','hyperbolic_quarter','mixed_half')
CONTROL_MODES=('euclidean_full','euclidean_chord','euclidean_pca_diag')
MODES=GEOMETRY_MODES+CONTROL_MODES
RADIUS=3.


def _matrix(x,name):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError(f'invalid {name}')
    return a


def _clip(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    scale=np.minimum(1.,RADIUS/np.maximum(norm,1e-300));z=x*scale
    return z,(scale,z,norm>RADIUS)


def _clip_back(g,aux):
    scale,z,active=aux
    return scale*(g-active*z*np.sum(g*z,axis=1,keepdims=True)/(RADIUS**2))


def _unit(x):
    # Smooth-ish explicit lower norm floor, avoids ill-defined zero direction.
    norm=np.linalg.norm(x,axis=1,keepdims=True);v=x/np.maximum(norm,1e-8)
    return v,(np.maximum(norm,1e-8),v,norm>1e-8)


def _unit_back(g,aux):
    norm,v,active=aux
    return (g-active*v*np.sum(g*v,axis=1,keepdims=True))/norm


def _euclidean(x,y):
    diff=x-y;return np.sum(diff**2,axis=1),2*diff,-2*diff


def _hyp(x,y,k):
    """Squared distance/gradients in normal coordinates, curvature -k.

    z = cosh(s rx)cosh(s ry)-k sinhc(s rx)sinhc(s ry)<x,y>.
    Use equivalent cosh(radius difference)+angular term to limit cancellation.
    Continuous Euclidean limit handled by the separate k=0 branch.
    """
    if not np.isfinite(k) or not .01<=k<=4.:raise ValueError('unsupported curvature')
    rx2=np.sum(x*x,axis=1);ry2=np.sum(y*y,axis=1);rx=np.sqrt(rx2);ry=np.sqrt(ry2);s=np.sqrt(k)
    ux=s*rx;uy=s*ry;ax=np.cosh(ux);ay=np.cosh(uy)
    bx=np.divide(np.sinh(ux),ux,out=np.ones_like(ux),where=ux!=0);by=np.divide(np.sinh(uy),uy,out=np.ones_like(uy),where=uy!=0)
    dot=np.sum(x*y,axis=1);angular=np.maximum(rx*ry-dot,0.)
    z=np.maximum(np.cosh(ux-uy)+k*bx*by*angular,1.)
    ac=np.arccosh(z);d=ac**2/k
    # derivative of acosh(z)^2 has finite limit 2 at z=1
    root=np.sqrt((z-1)*(z+1));coeff=(2/k)*np.divide(ac,root,out=np.ones_like(root),where=root>0)
    # (a-b)/r², using Taylor around zero to avoid subtractive cancellation.
    dx=np.divide(ax-bx,rx2,out=np.full_like(rx2,k/3),where=rx2>1e-8);dy=np.divide(ay-by,ry2,out=np.full_like(ry2,k/3),where=ry2>1e-8)
    dx=np.where(rx2<=1e-8,k/3+k*k*rx2/30,dx);dy=np.where(ry2<=1e-8,k/3+k*k*ry2/30,dy)
    gx=coeff[:,None]*(k*(bx*ay-by*dx*dot)[:,None]*x-k*(bx*by)[:,None]*y)
    gy=coeff[:,None]*(k*(by*ax-bx*dy*dot)[:,None]*y-k*(bx*by)[:,None]*x)
    return d,gx,gy


def _distance_gradient(x,y,mode):
    """Same radius cap for all arms, squared Riemannian/chord distance."""
    x,xc=_clip(x);y,yc=_clip(y)
    if mode=='euclidean_chord':
        x,xu=_unit(x);y,yu=_unit(y);d,gx,gy=_euclidean(x,y);gx=_unit_back(gx,xu);gy=_unit_back(gy,yu)
    elif mode in ('euclidean_full','euclidean_pca_diag'):d,gx,gy=_euclidean(x,y)
    elif mode in ('hyperbolic_1','hyperbolic_quarter'):d,gx,gy=_hyp(x,y,1. if mode=='hyperbolic_1' else .25)
    elif mode=='mixed_half':
        h=x.shape[1]//2;dh,gxh,gyh=_hyp(x[:,:h],y[:,:h],1.);de,gxe,gye=_euclidean(x[:,h:],y[:,h:]);d=dh+de;gx=np.c_[gxh,gxe];gy=np.c_[gyh,gye]
    else:raise ValueError('invalid metric mode')
    same=np.all(x==y,axis=1)
    d[same]=0.;gx[same]=0.;gy[same]=0.
    return d,_clip_back(gx,xc),_clip_back(gy,yc)


def dist_and_gradient(x,y,mode):
    x=_matrix(x,'left');y=_matrix(y,'right')
    if x.shape!=y.shape or x.shape[1] not in OUTPUT_DIMS:raise ValueError('incompatible width')
    if np.max(np.abs(x))>1e6 or np.max(np.abs(y))>1e6:raise ValueError('unsupported tangent input')
    return _distance_gradient(x,y,mode)


def _digest_array(h,x):
    a=np.ascontiguousarray(x,dtype='<f8');h.update(str(a.shape).encode()+b'\0');h.update(a.tobytes())


@dataclass(frozen=True,eq=False)
class LexicalMetric:
    mode:str
    projection:np.ndarray
    query_bias:np.ndarray
    fit_digest:str

    def __post_init__(self):
        if self.mode not in MODES:raise ValueError('invalid mode')
        w=np.array(self.projection,dtype=np.float64,copy=True);b=np.array(self.query_bias,dtype=np.float64,copy=True)
        if w.ndim!=2 or w.shape[0]!=INPUT_DIM or w.shape[1] not in OUTPUT_DIMS or b.shape!=(w.shape[1],) or not np.isfinite(w).all() or not np.isfinite(b).all():raise ValueError('invalid state')
        if np.max(np.abs(w))>1e4 or np.max(np.abs(b))>1e4:raise ValueError('unsupported state magnitude')
        if not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest):raise ValueError('invalid fit digest')
        w=np.frombuffer(w.tobytes(),dtype=np.float64).reshape(w.shape);b=np.frombuffer(b.tobytes(),dtype=np.float64).reshape(b.shape);object.__setattr__(self,'projection',w);object.__setattr__(self,'query_bias',b)

    @property
    def retained_numeric_bytes(self):return self.projection.nbytes+self.query_bias.nbytes+8 # k slot also E

    @property
    def state_digest(self):
        h=hashlib.sha256(b'GEO10:lexical:v1\0'+self.mode.encode()+b'\0'+self.fit_digest.encode());_digest_array(h,self.projection);_digest_array(h,self.query_bias);return h.hexdigest()

    def score_list(self,query,candidates):
        """Compatibility scores for explicit supplied candidates only; not authority."""
        q=_matrix(query,'query');c=np.asarray(candidates,dtype=np.float64)
        if q.shape[1]!=INPUT_DIM or c.ndim!=3 or c.shape[0]!=q.shape[0] or c.shape[1]<1 or c.shape[2]!=INPUT_DIM or not np.isfinite(c).all():raise ValueError('invalid supplied candidates')
        if np.max(np.abs(q))>1e3 or np.max(np.abs(c))>1e3:raise ValueError('unsupported feature magnitude')
        qz=q@self.projection+self.query_bias;cz=c@self.projection
        # All arms evaluate exactly the same supplied list, no graph or approximate search.
        qr=np.repeat(qz,c.shape[1],axis=0);flat=cz.reshape(-1,qz.shape[1]);d,_,_=_distance_gradient(qr,flat,self.mode)
        return -d.reshape(c.shape[:2])


def _init_projection(x,width,seed):
    # Fixed orthonormal source-coordinate initialization, same for all modes
    # except explicit FIT-only PCA+diagonal control. Never reads CAL/HELD.
    rng=np.random.default_rng(seed);w=np.linalg.qr(rng.normal(size=(INPUT_DIM,width)),mode='reduced')[0];return np.ascontiguousarray(w*np.sqrt(INPUT_DIM/width))


def fit_metric(queries,candidates,positive_index,mode,width,fit_digest,*,seed=1,lr=.01,epochs=20,batch_size=128):
    q=_matrix(queries,'queries');c=np.asarray(candidates,dtype=np.float64);p=np.asarray(positive_index,dtype=np.int64)
    if mode not in MODES or q.shape[1]!=INPUT_DIM or c.ndim!=3 or c.shape[0]!=len(q) or c.shape[1]<3 or c.shape[2]!=INPUT_DIM or p.shape!=(len(q),) or np.any(p<0) or np.any(p>=c.shape[1]) or not np.isfinite(c).all() or width not in OUTPUT_DIMS:raise ValueError('invalid fit inventory')
    if not np.isfinite(lr) or not 0<lr<=.1 or not 1<=epochs<=200 or batch_size<1:raise ValueError('invalid fit budget')
    if np.max(np.abs(q))>1e3 or np.max(np.abs(c))>1e3:raise ValueError('invalid source coordinates')
    rng=np.random.default_rng(seed+7919);diag=mode=='euclidean_pca_diag'
    base=_init_projection(q,width,seed)
    if diag:
        # Uncentered FIT-only PCA, no query/candidate leakage across source groups.
        fit_features=np.concatenate([q,c.reshape(-1,INPUT_DIM)],axis=0);_,vec=np.linalg.eigh(fit_features.T@fit_features);base=np.ascontiguousarray(vec[:,-width:]*np.sqrt(INPUT_DIM/width))
        var=np.zeros(width)
    else:var=base.copy()
    b=np.zeros(width);mv=np.zeros_like(var);vv=np.zeros_like(var);mb=np.zeros_like(b);vb=np.zeros_like(b);step=0
    history=[]
    for _ in range(epochs):
        loss=0.;perm=rng.permutation(len(q))
        for start in range(0,len(q),batch_size):
            j=perm[start:start+batch_size];pp=p[j];n=rng.integers(0,c.shape[1]-1,size=(len(j),2));n+=n>=pp[:,None]
            # Two negatives per positive, identical explicit training schedule.
            f=np.repeat(q[j],2,axis=0);pos=np.repeat(c[j,pp],2,axis=0);neg=c[j[:,None],n].reshape(-1,INPUT_DIM)
            w=base*np.exp(np.clip(var,-3,3))[None,:] if diag else var
            x=f@w+b;y=pos@w;z=neg@w
            dp,gxp,gyp=_distance_gradient(x,y,mode);dn,gxn,gyn=_distance_gradient(x,z,mode)
            margin=.2+dp-dn;coeff=np.exp(-np.logaddexp(0.,-margin))/len(f)
            loss+=float(np.sum(np.logaddexp(0.,margin)))
            gx=(gxp-gxn)*coeff[:,None];gy=gyp*coeff[:,None];gz=-gyn*coeff[:,None]
            gw=f.T@gx+pos.T@gy+neg.T@gz+1e-4*(w-base);gb=gx.sum(0)+1e-4*b
            gv=np.sum(gw*w,axis=0) if diag else gw
            scale=min(1.,5/max(np.linalg.norm(gv),np.linalg.norm(gb),1e-12));gv*=scale;gb*=scale;step+=1
            mv=.9*mv+.1*gv;vv=.999*vv+.001*gv**2;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb**2
            alpha=lr*np.sqrt(1-.999**step)/(1-.9**step)
            var-=alpha*mv/(np.sqrt(vv)+1e-8);b-=alpha*mb/(np.sqrt(vb)+1e-8)
            if diag:var=np.clip(var,-3,3)
        history.append(loss/(2*len(q)))
    w=base*np.exp(var)[None,:] if diag else var
    return LexicalMetric(mode,w,b,fit_digest),history

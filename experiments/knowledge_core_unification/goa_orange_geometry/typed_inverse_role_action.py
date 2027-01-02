"""Explicit involutive typed role-marker action; no new fact or language claim."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .contextual_relation_orientation import D,RelationRow,dense,nominal,hashed,norm,role_features
from .predictive_geometry_uncertainty import group_weights
def inverse_permutation(labels):
    p=np.asarray([labels.index(RelationRow(0,(),('a',),(),('b',),(),k).swapped().label)for k in labels],int)
    if not np.array_equal(p[p],np.arange(len(labels))):raise ValueError("involutive typed label schema")
    return p
def canonical(row):return row if row.order else row.swapped()
def support_mask(scores,support):
    s=np.array(scores,copy=True);m=np.asarray(support,bool)
    if m.shape!=(s.shape[1],)or not m.any()or not np.isfinite(s).all():raise ValueError("explicit supported natural label set")
    s[:,~m]=-1e6;return s
def typed_pair(natural_logits,swap_logits,perm,support,mode):
    a=np.asarray(natural_logits,float);b=np.asarray(swap_logits,float);p=np.asarray(perm,int)
    if a.shape!=b.shape or a.ndim!=2 or p.shape!=(a.shape[1],)or not np.array_equal(p[p],np.arange(len(p))):raise ValueError("bounded typed pair")
    if mode=='canonical':z=support_mask(a,support)
    elif mode=='symmetrize':z=support_mask(.5*(a+b[:,p]),support)
    else:raise ValueError("known action")
    return z,z[:,p].copy()
def flat_odd(r):
    # Same 64 even + 192 odd dimensions, no cross-role product.
    c=dense(r,'geometry')[:D]
    ds=[]
    for salt in ('odd0','odd1','odd2'):
        def f(seq):
            z={}
            for w in seq:
                key=salt+':'+w;z[key]=z.get(key,0.)+1
                p='^'+w+'$'
                for j in range(len(p)-2):
                    key=salt+':char:'+p[j:j+3];z[key]=z.get(key,0.)+.5
            return hashed(z,D)
        ds.append(norm(f(r.e1)-f(r.e2)))
    return np.r_[c,*ds]
def fold(x,dim=124):
    x=np.asarray(x,float);z=np.zeros(dim)
    # Fixed deterministic coordinate folding, no learned projection/codebook.
    for j,v in enumerate(x):
        i=(j*2654435761+1013904223)%dim;z[i]+=v*(-1 if ((j*2246822519)>>9)&1 else 1)
    return norm(z)
def schema(p,even=D,dim=4*D):
    p=np.asarray(p,int)
    if p.ndim!=1 or not len(p)or np.any(p<0)or np.any(p>=len(p))or not np.array_equal(p[p],np.arange(len(p)))or not 0<even<=dim:raise ValueError("valid inverse schema")
    pairs=[(i,int(p[i]))for i in range(len(p))if i<p[i]];selfidx=[i for i in range(len(p))if i==p[i]]
    return pairs,selfidx,len(pairs)*(dim+1)+len(selfidx)*(even+1)
def tied_logits(X,t,p,even=D):
    X=np.asarray(X,float)
    if X.ndim!=2 or not np.isfinite(X).all():raise ValueError("finite composition features")
    pairs,selfidx,n=schema(p,even,X.shape[1]);t=np.asarray(t,float)
    if t.shape!=(n,)or not np.isfinite(t).all():raise ValueError("exact tied coefficient layout")
    E=X[:,:even];O=X[:,even:];s=np.zeros((len(X),len(p)));k=0
    for a,b in pairs:
        u=t[k:k+even];v=t[k+even:k+X.shape[1]];bias=t[k+X.shape[1]];k+=X.shape[1]+1
        e=E@u+bias;o=O@v;s[:,a]=e+o;s[:,b]=e-o
    for a in selfidx:
        s[:,a]=E@t[k:k+even]+t[k+even];k+=even+1
    return s
def fit_tied(X,y,groups,p,support,reg,initial=None,maxiter=180):
    X=np.asarray(X,float);y=np.asarray(y,int);p=np.asarray(p,int);support=np.asarray(support,bool);w=group_weights(groups);dim=X.shape[1];even=D
    ps,ss,n=schema(p,even,dim);E=X[:,:even];O=X[:,even:]
    if y.shape!=(len(X),)or support.shape!=(len(p),)or np.any(y<0)or np.any(y>=len(p))or not np.isfinite(X).all()or not np.isfinite(reg)or reg<=0 or not support[y].all():raise ValueError("natural label support required")
    def objective(t):
        s=support_mask(tied_logits(X,t,p),support);l=logsumexp(s,axis=1);q=np.exp(s-l[:,None]);q[np.arange(len(y)),y]-=1;q*=w[:,None]
        # Unsupported natural logits are constant, not learned.
        q[:,~support]=0.;g=[]
        for a,b in ps:
            e=q[:,a]+q[:,b];o=q[:,a]-q[:,b]
            g.extend(E.T@e);g.extend(O.T@o);g.append(float(e.sum()))
        for a in ss:g.extend(E.T@q[:,a]);g.append(float(q[:,a].sum()))
        return float(w@(l-s[np.arange(len(y)),y])+reg*np.mean(t*t)),np.asarray(g)+2*reg*t/len(t)
    q=minimize(objective,np.zeros(n)if initial is None else initial,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-6})
    return q.x,dict(converged=bool(q.success),steps=int(q.nit),loss=float(q.fun))
def action_loss_parity(X,t,y,p,support):
    # Derived exact swap features, not an independent training witness.
    x=X.copy();x[:,D:]*=-1
    a=support_mask(tied_logits(X,t,p),support);b=support_mask(tied_logits(x,t,p),support[p])
    la=logsumexp(a,axis=1)-a[np.arange(len(y)),y];lb=logsumexp(b,axis=1)-b[np.arange(len(y)),p[y]]
    return float(np.max(abs(a-b[:,p]))),float(np.max(abs(la-lb)))

def typed_predict(natural_logits,perm,support):
    """Stable canonical tie choice, then label action; not independent swapped argmax."""
    a=support_mask(natural_logits,support);p=np.asarray(perm,int)
    if p.shape!=(a.shape[1],)or not np.array_equal(p[p],np.arange(len(p))):raise ValueError("inverse label action")
    y=np.argmax(a,axis=1)
    return y,p[y]

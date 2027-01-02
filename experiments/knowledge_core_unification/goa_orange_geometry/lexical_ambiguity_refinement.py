"""Research lexical-first margin-gated residuals, not truth acceptance."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .lexical_directed_contrastive import DIM,rank_stats,LexList,words,lemma
from .predictive_geometry_uncertainty import group_weights

def margin(scores,mask):
    s=np.asarray(scores,float)
    if s.shape!=mask.shape or not np.isfinite(s).all()or np.any(mask.sum(axis=1)<2):raise ValueError("finite explicit rival inventory")
    a=np.sort(np.where(mask,s,np.inf),axis=1)
    return a[:,1]-a[:,0]

def subset(inv,m):
    return LexList(*(getattr(inv,k)[m]for k in ('q','y','mask','pos','groups','source','candidate','no_phrase')))

def gate_score(base,delta,mask,th,alpha):
    if base.shape!=delta.shape or not np.isfinite(delta).all()or not np.isfinite(alpha)or not np.isfinite(th)or not 0<=alpha<=1:raise ValueError("finite bounded residual")
    g=margin(base,mask)<=th
    if alpha==0:g=np.zeros_like(g)
    q=np.array(base,copy=True);q[g]+=alpha*delta[g]
    if q[~g].tobytes()!=base[~g].tobytes():raise AssertionError("outside lexical gate changed")
    return q,g

def directed_features(inv):
    return np.concatenate((-2*inv.q[:,None]*inv.y,inv.y**2),axis=2)/DIM
def node_text(n):
    l=set(w for a in n.lemmas for w in words(a));g=set(words(n.definition));allw=l|g;phrase=tuple(' '+s+' 'for s in lemma(n)if s);text=' '+' '.join(words(' '.join(n.lemmas)+' '+n.definition))+' '
    return l,g,allw,phrase,text

def lexical_features(inv,nodes,raw,sparse,space,cos,bm,hashcos):
    # Input scalar scores lower better; lexical features use positive similarities.
    cache={int(i):node_text(nodes[int(i)])for i in np.unique(np.r_[inv.source,inv.candidate[inv.mask]])};n,K=inv.mask.shape
    f=np.zeros((n,K,16));f[:,:,0]=-cos;f[:,:,1]=-bm;f[:,:,2]=-hashcos
    def jac(a,b):return len(a&b)/max(1,len(a|b))
    for i,src in enumerate(inv.source):
        al,ag,aw,ap,at=cache[int(src)]
        for j in np.flatnonzero(inv.mask[i]):
            c=int(inv.candidate[i,j]);bl,bg,bw,bp,bt=cache[c];inter=len(aw&bw)
            f[i,j,3:]=[raw[int(src)]@raw[c],jac(al,bl),len(al&bl)/max(1,len(bl)),len(ag&bl)/max(1,len(bl)),len(bg&al)/max(1,len(al)),
                       float(any(p in at for p in bp)),float(any(p in bt for p in ap)),jac(aw,bw),inter/max(1,len(aw)),inter/max(1,len(bw)),jac(ag,bg),
                       np.log((len(aw)+1)/(len(bw)+1)),float(bool(set(ap)&set(bp)))]
    # Per candidate-list normalization, no outcome labels. Fixed 8 basis/feature=128.
    m=inv.mask[:,:,None];mu=np.sum(np.where(m,f,0.),axis=1)/m.sum(axis=1)
    z=f-mu[:,None];sd=np.sqrt(np.sum(np.where(m,z*z,0.),axis=1)/m.sum(axis=1));z=z/np.maximum(sd[:,None],1e-8)
    z=np.clip(z,-8.,8.)
    return np.concatenate([z]+[np.maximum(z-h,0.)for h in (-2.,-1.,-.5,0.,.5,1.,2.)],axis=2)/np.sqrt(128.)

def fit_residual(inv,base,H,pos,reg,initial=None,maxiter=180):
    p=np.asarray(pos,bool);w=group_weights(inv.groups)
    if H.shape!=(*inv.mask.shape,128)or base.shape!=inv.mask.shape or not np.isfinite(base).all()or not np.isfinite(H).all()or not np.isfinite(reg)or reg<=0 or p.shape!=inv.pos.shape or np.any(p&~inv.mask)or not p.any(axis=1).all():raise ValueError("matched explicit residual feature inventory")
    def objective(t):
        s=base+H@t;l=logsumexp(np.where(inv.mask,-s,-np.inf),axis=1);lp=logsumexp(np.where(p,-s,-np.inf),axis=1)
        pr=np.exp(np.where(inv.mask,-s-l[:,None],-np.inf));pp=np.exp(np.where(p,-s-lp[:,None],-np.inf));e=(pp-pr)*w[:,None]
        return float(w@(l-lp)+reg*np.mean(t*t)),np.einsum('nk,nkd->d',e,H)+2*reg*t/len(t)
    q=minimize(objective,np.zeros(128)if initial is None else initial,jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*128,options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-6})
    return q.x,dict(converged=bool(q.success),steps=int(q.nit),loss=float(q.fun))
def acceptance(scores,inv,threshold):
    if np.isnan(threshold):raise ValueError("explicit acceptance threshold")
    m=margin(scores,inv.mask);o=np.argmin(np.where(inv.mask,scores,np.inf),axis=1);ok=(m>0)&(m>=threshold);correct=inv.pos[np.arange(len(o)),o]
    n=int(ok.sum());tp=int(np.sum(ok&correct))
    return dict(n=len(o),accepted=n,coverage=n/len(o),correct=tp,false_accept=n-tp,precision=tp/n if n else None,groups=len(np.unique(inv.groups[ok])))
def fit_acceptance(scores,inv):
    m=margin(scores,inv.mask);opts=[]
    for q in (0.,.25,.5,.75,.9,.95):
        th=float(np.quantile(m,q));r=acceptance(scores,inv,th);opts.append(dict(threshold=th,**r))
    valid=[r for r in opts if r['accepted']>=20 and r['groups']>=2 and r['precision']>=.90]
    return (max(valid,key=lambda r:(r['accepted'],r['precision']))['threshold']if valid else None),opts

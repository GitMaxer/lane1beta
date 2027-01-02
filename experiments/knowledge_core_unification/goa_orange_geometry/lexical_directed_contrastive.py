"""Finite multi-positive observed direct lexical ranking; no fact authority."""
from dataclasses import dataclass
import hashlib,collections,re
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .predictive_geometry_uncertainty import group_weights
DIM=64
NWORD=re.compile(r'[a-z0-9]+')
def words(s):return NWORD.findall(s.lower())
def lemma(n):return tuple(' '.join(words(l))for l in n.lemmas)
def document(n):
    l=collections.Counter(w for a in n.lemmas for w in words(a));g=collections.Counter(words(n.definition))
    return l,g
def terms(n):
    l,g=document(n);out=collections.Counter()
    for c,scale in ((l,2.),(g,1.)):
        for w,v in c.items():
            out['w:'+w]+=scale*v
            p='^'+w+'$'
            for j in range(len(p)-2):out['c:'+p[j:j+3]]+=.5*scale*v
    return out
@dataclass(frozen=True)
class LexSpace:
    idf:dict
    word_idf:dict
    n:int
    avg_len:float
    @property
    def numeric_bytes(self):return 8*(len(self.idf)+len(self.word_idf)+2)
    @property
    def key_bytes(self):return sum(len(k.encode())for k in self.idf)+sum(len(k.encode())for k in self.word_idf)
def fit_space(nodes):
    d=collections.Counter();wd=collections.Counter();n=0;length=0.
    for v in nodes:
        c=terms(v);d.update(c.keys());a,b=document(v);w=a.copy();w.update(a);w.update(b);wd.update(w.keys());length+=sum(w.values());n+=1
    if n<2:raise ValueError("FIT-only lexical document bank")
    return LexSpace({k:min(8.,np.log((n+1)/(v+1))+1)for k,v in d.items()},{k:float(np.log(1+(n-v+.5)/(v+.5)))for k,v in wd.items()},n,length/n)
def hash_vector(node,space):
    a=np.zeros(DIM);unseen=min(8.,np.log(space.n+1)+1)
    for k,v in terms(node).items():
        h=hashlib.sha256(b'GEO45:independent-text:v1\0'+k.encode()).digest();i=int.from_bytes(h[:8],'little')%DIM
        a[i]+=(1 if h[8]&1 else -1)*np.sqrt(v)*space.idf.get(k,unseen)
    return a*np.sqrt(DIM)/max(np.linalg.norm(a),1e-12)
def sparse_doc(node,space):
    a,b=document(node);a.update(a.copy());a.update(b);unseen=float(np.log(1+(space.n+.5)/.5))
    v={k:np.sqrt(v)*space.word_idf.get(k,unseen)for k,v in a.items()};norm=np.sqrt(sum(t*t for t in v.values()))
    return a,{k:t/max(norm,1e-12)for k,t in v.items()}
def text_scores(q,c,space):
    qt,qv=q;ct,cv=c
    cos=sum(v*cv.get(k,0.)for k,v in qv.items())
    L=sum(ct.values());K=1.2*(.25+.75*L/max(space.avg_len,1e-12));unseen=float(np.log(1+(space.n+.5)/.5))
    bm=sum(np.log1p(v)*space.word_idf.get(k,unseen)*(2.2*ct[k]/(ct[k]+K))for k,v in qt.items()if k in ct)
    return cos,bm

def split_lemma(nodes,groups):
    part={int(g):i for i,gg in enumerate(groups)for g in gg};seen=collections.defaultdict(set)
    for n in nodes.values():
        if n.group in part:
            for l in lemma(n):seen[l].add(part[n.group])
    keep={i for i,n in nodes.items()if n.group in part and all(len(seen[l])==1 for l in lemma(n))}
    return keep,part

@dataclass(frozen=True)
class LexList:
    q:np.ndarray
    y:np.ndarray
    mask:np.ndarray
    pos:np.ndarray
    groups:np.ndarray
    source:np.ndarray
    candidate:np.ndarray
    no_phrase:np.ndarray
    def __post_init__(self):
        n,K=self.mask.shape
        if self.q.shape!=(n,DIM)or self.y.shape!=(n,K,DIM)or self.pos.shape!=(n,K)or self.groups.shape!=(n,)or self.source.shape!=(n,)or self.candidate.shape!=(n,K)or self.no_phrase.shape!=(n,)or not n or np.any(self.pos&~self.mask)or not np.all(self.pos.any(axis=1))or not np.all((self.mask&~self.pos).any(axis=1))or not np.isfinite(self.q).all()or not np.isfinite(self.y).all():raise ValueError("explicit positive set and rivals")
        for k in ('q','y','mask','pos','groups','source','candidate','no_phrase'):
            a=np.array(getattr(self,k),copy=True);a.flags.writeable=False;object.__setattr__(self,k,a)
    def digest(self):
        h=hashlib.sha256(b'GEO45:lexical-list:v1\0')
        for k in ('source','candidate','mask','pos','groups','q','y','no_phrase'):
            a=np.ascontiguousarray(getattr(self,k));h.update(str(a.shape).encode()+b'\0');h.update(a.tobytes())
        return h.hexdigest()
def sham(inv,seed):
    r=np.random.default_rng(seed);p=np.zeros_like(inv.pos)
    for i in range(len(p)):
        n=int(inv.pos[i].sum());ids=np.flatnonzero(inv.mask[i]&~inv.pos[i])
        if len(ids)<n:raise ValueError("insufficient sham rival positions")
        p[i,r.choice(ids,n,replace=False)]=True
    return p

def rank_stats(s,inv):
    # Lower is better. Filter other explicitly observed positives from each
    # positive's rival ranking. Pessimistic ties; any observed positive top1.
    s=np.asarray(s,float)
    if s.shape!=inv.mask.shape or not np.isfinite(s).all():raise ValueError("explicit finite scores")
    vals=[];best=[];rec=[]
    for i in range(len(s)):
        p=s[i,inv.pos[i]];r=s[i,inv.mask[i]&~inv.pos[i]]
        rank=1+(r[None]<=p[:,None]).sum(axis=1);vals.append(float(np.mean(1/rank)));best.append(int(np.min(rank)))
        allv=s[i,inv.mask[i]];rall=(allv[None]<=p[:,None]).sum(axis=1);rec.append(float(np.mean(rall<=10)))
    vals=np.asarray(vals);best=np.asarray(best);rec=np.asarray(rec)
    def part(m):
        z={str(int(g)):dict(n=int(np.sum(m&(inv.groups==g))),mrr=float(np.mean(vals[m&(inv.groups==g)])))for g in np.unique(inv.groups[m])}
        return dict(n=int(m.sum()),macro_mrr=float(np.mean([a['mrr']for a in z.values()]))if z else None,any_top1=int(np.sum(best[m]==1)),recall10=float(np.mean(rec[m]))if m.any()else None,per_group=z)
    d=part(np.ones(len(vals),bool));d['no_phrase']=part(inv.no_phrase);d['positive_count']=int(inv.pos.sum());return d

def raw_score(inv,mode,t=None):
    if mode=='cos':return -np.einsum('nd,nkd->nk',inv.q,inv.y)/DIM
    if mode=='affine':return np.mean((inv.q@t[0]+t[1])[:,None]**2+inv.y**2-2*(inv.q@t[0]+t[1])[:,None]*inv.y,axis=2)
    if mode=='low_affine':return np.mean(((inv.q@t[0])@t[1]+t[2])[:,None]**2+inv.y**2-2*((inv.q@t[0])@t[1]+t[2])[:,None]*inv.y,axis=2)
    if mode=='rawdiag':return np.einsum('nkd,d->nk',(inv.q[:,None]-inv.y)**2,t)/DIM
    if mode=='diag':return (-2*np.einsum('nd,nkd->nk',inv.q*t[:DIM],inv.y)+inv.y**2@t[DIM:])/DIM
    if mode=='full':return (-2*np.einsum('nd,nkd->nk',inv.q@t[:-DIM].reshape(DIM,DIM),inv.y)+inv.y**2@t[-DIM:])/DIM
    if mode=='rank4':
        w=t[:DIM];u=t[DIM:5*DIM].reshape(DIM,4);v=t[5*DIM:9*DIM].reshape(DIM,4)
        return (-2*np.einsum('nd,nkd->nk',inv.q*w+(inv.q@u)@v.T,inv.y)+inv.y**2@t[-DIM:])/DIM
    raise ValueError("known lexical score")

def fit_affine(inv,reg,rank=None):
    w=group_weights(inv.groups);yy=np.einsum('nk,nkd->nd',inv.pos,inv.y)/inv.pos.sum(axis=1)[:,None]
    xm=w@inv.q;ym=w@yy;x=inv.q-xm;y=yy-ym
    C=x.T@(w[:,None]*x);G=x.T@(w[:,None]*y);lam=reg*max(np.trace(C)/DIM,1e-12)
    C=C+lam*np.eye(DIM);W=np.linalg.solve(C,G)
    if rank is None:return W,ym-xm@W
    # Optimal reduced-rank penalized linear fit in whitened input metric.
    e,U=np.linalg.eigh(C);S=(U*np.sqrt(e))@U.T;Si=(U/np.sqrt(e))@U.T
    u,s,v=np.linalg.svd(S@W,full_matrices=False);L=Si@u[:,:rank]*np.sqrt(s[:rank]);R=v[:rank]*np.sqrt(s[:rank])[:,None]
    return L,R,ym-(xm@L)@R

def fit_directed(inv,pos,mode,reg,seed,initial=None,maxiter=180):
    p=np.asarray(pos,bool);w=group_weights(inv.groups);Y2=inv.y**2;X=inv.q
    if p.shape!=inv.pos.shape or np.any(p&~inv.mask)or np.any(~p.any(axis=1)):raise ValueError("explicit observed positive mask")
    if mode=='rawdiag':center=np.ones(DIM);bounds=[(0.,8.)]*DIM
    elif mode=='diag':center=np.ones(2*DIM);bounds=[(-8.,8.)]*DIM+[(0.,8.)]*DIM
    elif mode=='full':center=np.r_[np.eye(DIM).ravel(),np.ones(DIM)];bounds=[(-8.,8.)]*(DIM*DIM)+[(0.,8.)]*DIM
    elif mode=='rank4':
        center=np.r_[np.ones(DIM),np.zeros(8*DIM),np.ones(DIM)]
        bounds=[(-8.,8.)]*(9*DIM)+[(0.,8.)]*DIM
        if initial is None:
            rng=np.random.default_rng(seed);initial=center.copy();initial[DIM:9*DIM]=rng.normal(scale=.03,size=8*DIM)
    else:raise ValueError("known mode")
    a=center if initial is None else initial
    def objective(t):
        s=raw_score(inv,mode,t);l=logsumexp(np.where(inv.mask,-s,-np.inf),axis=1);lp=logsumexp(np.where(p,-s,-np.inf),axis=1)
        pr=np.exp(np.where(inv.mask,-s-l[:,None],-np.inf));pp=np.exp(np.where(p,-s-lp[:,None],-np.inf));e=(pp-pr)*w[:,None]
        # d/dscore loss = positive softmax minus inventory softmax.
        dy=np.einsum('nk,nkd->nd',e,inv.y);gp=np.einsum('nk,nkd->d',e,Y2)/DIM
        if mode=='rawdiag':g=np.einsum('nk,nkd->d',e,(X[:,None]-inv.y)**2)/DIM
        elif mode=='diag':g=np.r_[-2*np.sum(X*dy,axis=0)/DIM,gp]
        else:
            G=-2*X.T@dy/DIM
            if mode=='full':g=np.r_[G.ravel(),gp]
            else:
                u=t[DIM:5*DIM].reshape(DIM,4);v=t[5*DIM:9*DIM].reshape(DIM,4)
                g=np.r_[np.diag(G),(G@v).ravel(),(G.T@u).ravel(),gp]
        d=t-center
        return float(w@(l-lp)+reg*np.mean(d*d)),g+2*reg*d/len(t)
    q=minimize(objective,a,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-6})
    return q.x,dict(converged=bool(q.success),steps=int(q.nit),loss=float(q.fun))

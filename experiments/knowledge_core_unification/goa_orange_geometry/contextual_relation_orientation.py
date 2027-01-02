"""Role-aware contextual relation classification, finite annotated corpus."""
from dataclasses import dataclass
import re,zipfile,hashlib,collections
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from .predictive_geometry_uncertainty import group_weights
ARCHIVE='3bfd3ed634d844c9f95d1e4a1bb042b1c6d498ed7b4182dcadecde9bb95a8e71'
TRAIN='c22fee88957d245a4b1650c6743eb8c594dcdeffc6a2aa1fa6cced059eebf0e3'
TEST='9ec7a35d5582b4da0fb72aa55a6121bc414ade573459e1dcf68bf189f8c18ae8'
KEY='c12e14456604480b2bcfe7f7a4b5806c14177b1dec0bcabb77e0d1baeab92169'
TOK=re.compile(r"[a-z0-9]+")
D=64
def tokens(s):return tuple(TOK.findall(s.lower()))
@dataclass(frozen=True)
class RelationRow:
    id:int
    before:tuple
    e1:tuple
    between:tuple
    e2:tuple
    after:tuple
    label:str
    order:bool=True
    @property
    def pair(self):return '|'.join(sorted((' '.join(self.e1),' '.join(self.e2))))
    @property
    def surface(self):return self.before+(self.e1 if self.order else self.e2)+self.between+(self.e2 if self.order else self.e1)+self.after
    def swapped(self):
        y=self.label.replace('(e1,e2)','(e2,e1)')if '(e1,e2)'in self.label else self.label.replace('(e2,e1)','(e1,e2)')
        return RelationRow(self.id,self.before,self.e2,self.between,self.e1,self.after,y,not self.order)
def parse(data):
    lines=data.decode('utf-8-sig').splitlines();rows=[]
    for i,line in enumerate(lines):
        if not re.match(r'^\d+\t"',line):continue
        sid,_,sent=line.partition('\t');label=lines[i+1].strip()
        m=re.fullmatch(r'"(.*?)<e1>(.*?)</e1>(.*?)<e2>(.*?)</e2>(.*?)"',sent,flags=re.S)
        if not m:raise ValueError("unexpected nominal span format")
        a,e1,b,e2,c=map(tokens,m.groups())
        if not e1 or not e2:raise ValueError("empty nominal span")
        rows.append(RelationRow(int(sid),a,e1,b,e2,c,label))
    if len(set(r.id for r in rows))!=len(rows):raise ValueError("duplicate annotation id")
    return rows
def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ARCHIVE:raise ValueError("source archive changed")
    with zipfile.ZipFile(path)as z:
        def read(suffix,digest):
            p=next(n for n in z.namelist()if n.endswith(suffix));a=z.read(p)
            if hashlib.sha256(a).hexdigest()!=digest:raise ValueError("source member changed")
            return a
        train=parse(read('training/TRAIN_FILE.TXT',TRAIN));test=parse(read('testing_keys/TEST_FILE_FULL.TXT',TEST));key=read('testing_keys/TEST_FILE_KEY.TXT',KEY).decode('utf-8-sig').splitlines()
        k=dict((int(l.split()[0]),''.join(l.split()[1:]))for l in key if l.strip())
        if len(train)!=8000 or len(test)!=2717 or len(k)!=2717 or any(k[r.id]!=r.label.split('(')[0]for r in test):raise ValueError("official held key mismatch")
    return train,test
def partition(train,test,seed):
    pairs=np.array(sorted({r.pair for r in train}));p=np.random.default_rng(seed).permutation(pairs);n=len(p)
    g=[set(a)for a in (p[:int(.6*n)],p[int(.6*n):int(.8*n)],p[int(.8*n):int(.9*n)],p[int(.9*n):])]
    rows=[[r for r in train if r.pair in a]for a in g]
    known=set(pairs);sent={r.surface for r in train}
    held=[r for r in test if r.pair not in known and r.surface not in sent]
    if any(set(a)&set(b)for i,a in enumerate(g)for b in g[:i])or set(r.pair for r in held)&known:raise AssertionError("nominal pair leakage")
    return (*rows,held)
def addgrams(out,seq,prefix,kmax=2,weight=1.):
    for k in range(1,kmax+1):
        for i in range(len(seq)-k+1):out[prefix+':'+str(k)+':'+ '_'.join(seq[i:i+k])]+=weight
def role_features(r,role=True):
    out=collections.Counter();addgrams(out,r.surface,'surface',2)
    if not role:return dict(out)
    a=('__e1__',)+r.e1+('__end1__',);b=('__e2__',)+r.e2+('__end2__',)
    surf=r.before+(a if r.order else b)+r.between+(b if r.order else a)+r.after
    addgrams(out,surf,'marked',2);addgrams(out,r.e1,'e1',2,2.);addgrams(out,r.e2,'e2',2,2.);addgrams(out,r.between,'between',3,2.)
    addgrams(out,r.before[-4:],'pre',2);addgrams(out,r.after[:4],'post',2)
    for name,seq in (('e1',r.e1),('e2',r.e2)):
        for w in seq:
            p='^'+w+'$'
            for j in range(len(p)-2):out[name+':char:'+p[j:j+3]]+=.5
    out['surface_first_role:'+('1'if r.order else'2')]=1.
    return dict(out)
def norm(a):
    return np.asarray(a,float)*np.sqrt(len(a))/max(np.linalg.norm(a),1e-12)
def hashed(feat,dim):
    a=np.zeros(dim)
    for k,v in sorted(feat.items()):
        h=hashlib.sha256(b'GEO47:contextual-source:v1\0'+k.encode()).digest();i=int.from_bytes(h[:8],'little')%dim
        a[i]+=(1 if h[8]&1 else -1)*np.sqrt(v)
    return norm(a)
def nominal(seq):
    f=collections.Counter(seq)
    for w in seq:
        p='^'+w+'$'
        for i in range(len(p)-2):f['char:'+p[i:i+3]]+=.5
    return hashed(f,D)
def dense(r,mode):
    if mode=='rolehash':return hashed(role_features(r,True),4*D)
    a=nominal(r.e1);b=nominal(r.e2);f=collections.Counter()
    addgrams(f,r.before[-4:],'pre',2);addgrams(f,r.between,'between',3,2.);addgrams(f,r.after[:4],'post',2)
    c=hashed(f,D);g=collections.Counter();addgrams(g,r.between,'between',3);between=hashed(g,D)
    if mode=='flat':return np.r_[c,a,b,between]
    if mode=='geometry':
        d=norm(a-b);cross=norm(c*d);skew=norm(a*np.roll(b,1)-b*np.roll(a,1))
        return np.r_[c,d,cross,skew]
    raise ValueError("known contextual composition")
def fit_logit(X,base,y,groups,reg,classes,initial=None,maxiter=180):
    X=np.asarray(X,float);base=np.asarray(base,float);y=np.asarray(y,int);w=group_weights(groups);dim=X.shape[1];m=len(y)
    if base.shape!=(m,classes)or y.shape!=(m,)or not np.isfinite(X).all()or not np.isfinite(base).all()or np.any(y<0)or np.any(y>=classes):raise ValueError("explicit relation annotation rows")
    def objective(t):
        W=t[:-classes].reshape(dim,classes);b=t[-classes:];s=base+X@W+b;l=logsumexp(s,axis=1);p=np.exp(s-l[:,None]);p[np.arange(m),y]-=1;p*=w[:,None]
        return float(w@(l-s[np.arange(m),y])+reg*np.mean(t*t)),np.r_[(X.T@p).ravel(),p.sum(axis=0)]+2*reg*t/len(t)
    q=minimize(objective,np.zeros(dim*classes+classes)if initial is None else initial,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-6})
    return q.x,dict(converged=bool(q.success),steps=int(q.nit),loss=float(q.fun))
def residual(X,t,classes):return X@t[:-classes].reshape(X.shape[1],classes)+t[-classes:]
def margins(s):
    a=np.sort(s,axis=1);return a[:,-1]-a[:,-2]
def gated(base,delta,threshold,alpha):
    if base.shape!=delta.shape or not np.isfinite(base).all()or not np.isfinite(delta).all()or not np.isfinite(threshold)or not np.isfinite(alpha)or not 0<=alpha<=1:raise ValueError("finite bounded contextual residual")
    g=margins(base)<=threshold
    if alpha==0:g=np.zeros_like(g)
    q=base.copy();q[g]+=alpha*delta[g]
    if q[~g].tobytes()!=base[~g].tobytes():raise AssertionError("outside contextual gate changed")
    return q,g
def permute_labels(y,seed):
    r=np.random.default_rng(seed);a=r.permutation(len(y));p=a[np.argsort(y[a],kind='stable')];n=int(max(collections.Counter(y).values()))
    if n*2>len(y):raise ValueError("cannot mismatch every label")
    out=np.asarray(y).copy();out[p]=y[np.roll(p,n)]
    if np.any(out==y):raise AssertionError("same-dose shuffle failed")
    return out
def metrics(s,y,labels):
    pred=np.argmax(s,axis=1);acc=float(np.mean(pred==y));vals={};fs=[];tp_type=0;tp_dir=0
    for i,k in enumerate(labels):
        a=y==i;b=pred==i;tp=int(np.sum(a&b));den=int(a.sum()+b.sum());f=2*tp/den if den else 0.;vals[k]=dict(n=int(a.sum()),f1=float(f),correct=tp)
        if k!='Other':fs.append(f)
    for a,b in zip(y,pred):
        la,lb=labels[a],labels[b]
        if la!='Other'and la.split('(')[0]==lb.split('(')[0]:tp_type+=1;tp_dir+=int(a==b)
    return dict(n=len(y),accuracy=acc,macro_f1=float(np.mean(fs)),type_correct=tp_type,direction_given_type=tp_dir/tp_type if tp_type else None,per_label=vals)
def conformal_fit(s,y,groups,coverage=.9):
    if not 0<coverage<1 or len(y)!=len(s)or len(groups)!=len(y)or not len(y)or not np.isfinite(s).all():raise ValueError("finite independent calibration groups")
    p=softmax(s,axis=1);z=1-p[np.arange(len(y)),y];v=[float(np.max(z[np.asarray(groups)==g]))for g in np.unique(groups)]
    rank=(9*(len(v)+1)+9)//10 if coverage==.9 else int(np.ceil((len(v)+1)*coverage))
    return dict(groups=len(v),rank=rank,threshold=float(np.sort(v)[rank-1])if rank<=len(v)else None)
def conformal_eval(s,y,groups,threshold):
    if threshold is not None and (not np.isfinite(threshold)or not 0<=threshold<=1):raise ValueError("bounded set threshold")
    p=softmax(s,axis=1);sets=np.ones_like(p,bool)if threshold is None else (1-p)<=threshold
    ok=sets[np.arange(len(y)),y];n=sets.sum(axis=1);single=n==1;correct=int(np.sum(single&ok));g=np.asarray(groups)
    return dict(n=len(y),covered=int(ok.sum()),coverage=float(ok.mean()),group_coverage=float(np.mean([np.all(ok[g==a])for a in np.unique(g)])),mean_size=float(n.mean()),singleton=int(single.sum()),singleton_correct=correct,singleton_false=int(single.sum())-correct,empty=int(np.sum(n==0)))

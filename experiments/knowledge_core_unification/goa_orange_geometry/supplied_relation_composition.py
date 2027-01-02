"""Finite supplied CLUTRR ordered chain composition, no graph paths/extraction."""
from dataclasses import dataclass
import ast,csv,hashlib,collections
from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
PINS={'train.csv':'38963d01a20789acdd38bc4a338f59070457928072f018657c9cb59e6d7447de','validation.csv':'418d712579e6c9bb3f0e835cb0971372c06bc7816ea97c5e2ac5f24d9b896e51','test.csv':'d49c7cbe4f575b48b279313e706ef43e127bfa85b0e860db94fdeb617aea07e9','rules_store.yaml':'122b57241d1cba17e6def0c246007e3e6a9b3c8c654290fecaca3e1fde5bf14a','relations_store.yaml':'c2b9e2723aea7007abb7418e97f294fa696a75c0466d0195c21d78c96c33363d'}
@dataclass(frozen=True)
class Chain:
    sid:str
    surface:tuple
    path:tuple
    nodes:tuple
    target:int
    target_surface:str
    gender:str
    proof:tuple
@dataclass(frozen=True)
class Schema:
    types:tuple
    surface:dict
    decoder:dict
    inverse:tuple
    official:dict
    reverse_closed:dict
def load(root):
    root=Path(root)
    for k,h in PINS.items():
        if hashlib.sha256((root/k).read_bytes()).hexdigest()!=h:raise ValueError("pinned source changed")
    rule=yaml.safe_load((root/'rules_store.yaml').read_text());rel=yaml.safe_load((root/'relations_store.yaml').read_text())
    F=rule['compositional']['family'];inv=dict(rule['inverse-equivalence']['family']);inv.update({v:k for k,v in list(inv.items())});inv.update(rule['symmetric']['family'])
    types=tuple(sorted(inv));ix={k:i for i,k in enumerate(types)};invp=tuple(ix[inv[k]]for k in types)
    if any(invp[invp[i]]!=i for i in range(len(types))):raise ValueError("involutive typed schema")
    surface={};decoder={}
    for k in types:
        for sex,v in rel[k].items():
            l=v['rel'].replace('neice','niece');surface[l]=(ix[k],sex);decoder[(ix[k],sex)]=l
    official={(ix[a],ix[b]):frozenset((ix[c],))for a,v in F.items()for b,c in v.items()}
    rc={k:set(v)for k,v in official.items()}
    for (a,b),c in official.items():rc.setdefault((invp[b],invp[a]),set()).update(invp[i]for i in c)
    sch=Schema(types,surface,decoder,invp,official,{k:frozenset(v)for k,v in rc.items()})
    splits={}
    for name in ('train','validation','test'):
        rows=[]
        with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='')as f:
            for z in csv.DictReader(f):
                labels=tuple(ast.literal_eval(z['edge_types']));edges=tuple(tuple(a)for a in ast.literal_eval(z['story_edges']));query=tuple(ast.literal_eval(z['query_edge']))
                if len(labels)!=len(edges)or '-'.join(labels)!=z['f_comb']or len(labels)!=int(z['task_name'].split('.')[-1])or any(edges[i][1]!=edges[i+1][0]for i in range(len(edges)-1))or query!=(edges[0][0],edges[-1][1])or not z['task_name'].startswith('task_1.'):raise ValueError("explicit supplied clean ordered chain mismatch")
                pp=tuple(surface[l][0]for l in labels);sex=surface[labels[-1]][1];target,sg=surface[z['target_text']]
                if sg!=sex:raise ValueError("target-role gender mismatch")
                pr=[]
                for item in ast.literal_eval(z['proof_state']):
                    for out,v in item.items():
                        if len(v)!=2:raise ValueError("explicit supplied binary proof required")
                        a,b=v
                        if a[0]==out[0]and a[2]==b[0]and b[2]==out[2]:pass
                        elif b[0]==out[0]and b[2]==a[0]and a[2]==out[2]:a,b=b,a
                        else:raise ValueError("supplied proof endpoints mismatch")
                        k=(surface[a[1]][0],surface[b[1]][0],surface[out[1]][0])
                        if surface[b[1]][1]!=surface[out[1]][1]:raise ValueError("proof gender mismatch")
                        pr.append(k)
                rows.append(Chain(z['id'],labels,pp,(edges[0][0],)+tuple(a[1]for a in edges),target,z['target_text'],sex,tuple(pr)))
        splits[name]=rows
    return sch,splits
def split_patterns(rows,seed):
    rng=np.random.default_rng(seed);groups=[set()for _ in range(3)]
    for l in (2,3):
        p=sorted({r.path for r in rows if len(r.path)==l});ix=rng.permutation(len(p));a=int(.6*len(p));b=int(.8*len(p))
        for g,ids in zip(groups,(ix[:a],ix[a:b],ix[b:])):
            g.update(p[i]for i in ids)
    return tuple([r for r in rows if r.path in g]for g in groups)
def rule_table(rows):
    t=collections.defaultdict(set)
    for r in rows:
        for a,b,c in r.proof:t[a,b].add(c)
    return {k:frozenset(v)for k,v in t.items()}
def cancel_identity(path,nodes):
    # Only cancel explicitly supplied repeated endpoint IDs in the ordered path;
    # no alternative edge discovery, no graph search.
    if len(nodes)!=len(path)+1:raise ValueError("explicit node path")
    v=[nodes[0]];r=[]
    for a,b in zip(path,nodes[1:]):
        if b in v:
            j=v.index(b);v=v[:j+1];r=r[:j]
        else:r.append(a);v.append(b)
    return tuple(r)
def chart_set(path,table,left=False):
    if not path:return frozenset()
    if left:
        a={path[0]}
        for b in path[1:]:a={c for i in a for c in table.get((i,b),())}
        return frozenset(a)
    n=len(path);c={(i,i+1):frozenset((a,))for i,a in enumerate(path)}
    for l in range(2,n+1):
        for i in range(n-l+1):
            j=i+l;v=set()
            for k in range(i+1,j):
                for a in c[i,k]:
                    for b in c[k,j]:v.update(table.get((a,b),()))
            c[i,j]=frozenset(v)
    return c[0,n]
def chart_prob(path,T,left=False):
    R=T.shape[0]
    if not path:return np.full(R,1/R)
    I=np.eye(R)
    if left:
        p=I[path[0]]
        for b in path[1:]:p=p@T[:,b,:]
        return p
    n=len(path);c={(i,i+1):I[a]for i,a in enumerate(path)}
    for l in range(2,n+1):
        for i in range(n-l+1):
            j=i+l;p=sum((np.einsum('a,b,abc->c',c[i,k],c[k,j],T)for k in range(i+1,j)),np.zeros(R))
            c[i,j]=p/max(p.sum(),1e-300)
    return c[0,n]
def local_logits(t,R,d,mode):
    if mode=='flat':
        a=t[:R*R].reshape(R,R);b=t[R*R:2*R*R].reshape(R,R);return a[:,None,:]+b[None,:,:]+t[-R:]
    U=t[:R*d].reshape(R,d);V=t[R*d:2*R*d].reshape(R,d);W=t[2*R*d:3*R*d].reshape(d,R)
    z=U[:,None]*V[None]if mode=='product'else U[:,None]+V[None]
    return z@W+t[-R:]
def fit_local(triples,R,d,mode,reg,seed,initial=None,maxiter=300):
    tr=np.asarray(triples,int);A,B,C=tr.T;N=len(tr)
    if not N:raise ValueError("explicit FIT binary proof steps required")
    if mode=='flat':size=2*R*R+R
    else:size=3*R*d+R
    rng=np.random.default_rng(seed);start=rng.normal(scale=.2,size=size)if initial is None else initial
    def objective(t):
        s=local_logits(t,R,d,mode)[A,B];l=logsumexp(s,axis=1);q=np.exp(s-l[:,None]);q[np.arange(N),C]-=1;q/=N
        if mode=='flat':
            du=np.zeros((R,R));dv=np.zeros_like(du);np.add.at(du,A,q);np.add.at(dv,B,q);grad=np.r_[du.ravel(),dv.ravel(),q.sum(axis=0)]
        else:
            U=t[:R*d].reshape(R,d);V=t[R*d:2*R*d].reshape(R,d);W=t[2*R*d:3*R*d].reshape(d,R)
            z=U[A]*V[B]if mode=='product'else U[A]+V[B];D=q@W.T;du=np.zeros_like(U);dv=np.zeros_like(V)
            np.add.at(du,A,D*V[B]if mode=='product'else D);np.add.at(dv,B,D*U[A]if mode=='product'else D)
            grad=np.r_[du.ravel(),dv.ravel(),(z.T@q).ravel(),q.sum(axis=0)]
        return float(np.mean(l-s[np.arange(N),C])+reg*np.mean(t*t)),grad+2*reg*t/len(t)
    q=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    return q.x,dict(converged=bool(q.success),steps=int(q.nit),loss=float(q.fun))
def tensor(t,R,d,mode):return softmax(local_logits(t,R,d,mode),axis=2)
def inverse_aug(triples,inv):
    return tuple(sorted(set(triples)|{(inv[b],inv[a],inv[c])for a,b,c in triples}))
def sequence_feature(path,R):
    counts=np.bincount(path,minlength=R)/max(len(path),1);first=np.eye(R)[path[0]];last=np.eye(R)[path[-1]]
    return np.r_[counts,first,last,np.log1p(len(path))]
def fit_sequence(rows,R,reg):
    by=collections.defaultdict(set)
    for r in rows:by[r.path].add(r.target)
    X=[];Y=[]
    for p,out in by.items():
        X.append(sequence_feature(p,R));v=np.zeros(R);v[list(out)]=1/len(out);Y.append(v)
    X=np.stack(X);Y=np.stack(Y);xm=X.mean(0);ym=Y.mean(0);x=X-xm;y=Y-ym;C=x.T@x/len(x);lam=reg*max(np.trace(C)/len(C),1e-12);W=np.linalg.solve(C+lam*np.eye(len(C)),x.T@y/len(x));return W,ym-xm@W
def sequence_prob(path,R,t):return softmax(sequence_feature(path,R)@t[0]+t[1])

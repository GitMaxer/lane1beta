"""Experimental lineage-string cross-view category prediction (not taxonomic truth).
No graph traversal; all features are explicitly supplied rank strings.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass,field
from hashlib import blake2b
from functools import lru_cache
import re
import numpy as np

RANKS=('d','p','c','o','f','g','s')
D=64;BLOCK=16

def parse_lineage(s):
    v=s.split(';')
    if len(v)!=7 or any(not x.startswith(k+'__')for x,k in zip(v,RANKS,strict=True)):raise ValueError('explicit seven rank lineage required')
    return tuple(x[3:]for x in v)

@lru_cache(maxsize=65536)
def _lex(s):
    a=np.zeros(BLOCK);s='^'+s.casefold()+'$'
    if s=='^$':return a
    for n in (2,3,4):
        for i in range(len(s)-n+1):
            t=blake2b(s[i:i+n].encode(),digest_size=8).digest();k=int.from_bytes(t,'little');a[k% BLOCK]+=1 if k&128 else -1
    norm=np.linalg.norm(a);return a/norm if norm else a

@lru_cache(maxsize=65536)
def _literal(s):
    if not s:return np.zeros(BLOCK)
    a=np.frombuffer(blake2b(s.encode(),digest_size=BLOCK).digest(),dtype=np.uint8)
    return np.where(a&1,1.,-1.)/np.sqrt(BLOCK)

@lru_cache(maxsize=65536)
def features(path):
    # Four distinct local factors; missing names zero rather than completion.
    name=path[-1];parent=path[-2]if len(path)>1 else '';higher=';'.join(f'{i}:{x}'for i,x in enumerate(path[:-2])if x)
    return np.concatenate((_lex(name),_literal(name),_lex(parent),_lex(higher)))*.5

def normalize_name(s):
    # A heuristic lexical prediction, not a verified alias rule.
    return re.sub(r'_[A-Z]+$','',re.sub(r'^Candidatus\s+','',s,flags=re.I)).casefold()

def group_weights(g):
    g=np.asarray(g);n=Counter(g.tolist());w=np.asarray([1/n[k]for k in g])
    return w/w.sum()

@dataclass(frozen=True)
class Candidate:
    label:str|None
    confidence:float
    execution_permitted:bool=field(default=False,init=False)

class FrequencyModel:
    def __init__(self,x,y,g,min_groups=1):
        self.data=defaultdict(Counter);self.groups=defaultdict(set);self.min_groups=min_groups
        w=group_weights(g)
        for a,b,k,v in zip(x,y,g,w,strict=True):
            for key in self.keys(a):
                self.data[key][b[-1]]+=float(v);self.groups[key].add(k)
        self.group_counts={k:len(v)for k,v in self.groups.items()};self.group_inventory_bytes=sum(8*len(v)for v in self.groups.values());del self.groups
    @staticmethod
    def keys(a):
        name=a[-1];out=[]
        if name:
            out.extend((('path',*a),('name_parent',name,a[-2]),('name',name),('normalized_name',normalize_name(name))))
        for i in range(len(a)-2,-1,-1):
            if a[i]:out.extend((('prefix',*a[:i+1]),('ancestor',i,a[i])))
        return (*out,('global',))
    def predict(self,x):
        out=[]
        for a in x:
            for k in self.keys(a):
                c=self.data.get(k);n=self.group_counts.get(k,0)
                if c and (n>=self.min_groups or k==('global',)):
                    label,v=min(c.items(),key=lambda z:(-z[1],z[0]));out.append(Candidate(label,float(v/sum(c.values())*n/(n+5))));break
            else:out.append(Candidate(None,0.))
        return out
    @property
    def logical_bytes(self):
        return sum(len(repr(k).encode())+sum(len(v.encode())+8 for v in c)+4 for k,c in self.data.items())

class GeometryModel:
    def __init__(self,x,y,g,kind='global',ridge=.01,rank=None):
        if kind not in ('global','orthogonal','factorized','local','lowrank'):raise ValueError('bounded geometry')
        self.kind=kind;self.ridge=ridge;X=np.asarray([features(t)for t in x]);Y=np.asarray([features(t)for t in y]);w=group_weights(g);xm=w@X;ym=w@Y;xc=X-xm;yc=Y-ym
        self.local={};self.target_paths=tuple(sorted(set(y)));self.target_features=np.asarray([features(t)for t in self.target_paths]);self.labels=np.asarray([t[-1]for t in self.target_paths]);self.target_norm=np.maximum(np.linalg.norm(self.target_features,axis=1),1e-12)
        if kind=='orthogonal':
            u,_,vh=np.linalg.svd(xc.T@(w[:,None]*yc),full_matrices=False);self.W=u@vh;self.b=ym-xm@self.W;self.model_bytes=self.W.nbytes+self.b.nbytes
        elif kind=='global':
            G=xc.T@(w[:,None]*xc);self.W=np.linalg.solve(G+(ridge*np.trace(G)/D+1e-8)*np.eye(D),xc.T@(w[:,None]*yc));self.b=ym-xm@self.W;self.model_bytes=self.W.nbytes+self.b.nbytes
        elif kind=='lowrank':
            if type(rank)is not int or not 1<=rank<=D:raise ValueError('explicit bounded reduced rank')
            G=xc.T@(w[:,None]*xc);L=np.linalg.cholesky(G+(ridge*np.trace(G)/D+1e-8)*np.eye(D));Z=np.linalg.solve(L,xc.T@(w[:,None]*yc));u,s,vh=np.linalg.svd(Z,full_matrices=False)
            self.left=np.linalg.solve(L.T,u[:,:rank]*s[:rank]);self.right=vh[:rank].copy();self.b=ym-xm@self.left@self.right;self.model_bytes=self.left.nbytes+self.right.nbytes+self.b.nbytes
        else:
            blocks=[]
            for j in range(4):
                sl=slice(j*BLOCK,(j+1)*BLOCK);a=xc[:,sl];b=yc[:,sl];G=a.T@(w[:,None]*a);blocks.append(np.linalg.solve(G+(ridge*np.trace(G)/BLOCK+1e-8)*np.eye(BLOCK),a.T@(w[:,None]*b)))
            self.blocks=tuple(blocks);self.b=ym-self._base(xm[None])[0];self.model_bytes=sum(a.nbytes for a in self.blocks)+self.b.nbytes
            if kind=='local':
                pred=self._base(X)+self.b;contexts=defaultdict(list)
                for i,a in enumerate(x):
                    if a[-2]:contexts[a[:-1]].append(i)
                # Same 33,280-byte numerical parameter + context-key budget
                # as global affine model; FIT groups only, explicit fallback.
                order=sorted(contexts,key=lambda k:(-len(set(g[i]for i in contexts[k])),k));budget=D*D*8+D*8
                for c in order:
                    ix=np.asarray(contexts[c]);ng=len(set(g[i]for i in ix));cost=2*D*8+len(repr(c).encode())+4
                    if ng<5 or self.model_bytes+cost>budget:continue
                    ww=group_weights(np.asarray(g)[ix]);xx=pred[ix];yy=Y[ix]-xx;mx=ww@xx;my=ww@yy;a=xx-mx;bb=yy-my
                    slope=np.sum(ww[:,None]*a*bb,axis=0)/(np.sum(ww[:,None]*a*a,axis=0)+ridge*.01+.001)
                    # Explicit shrink by independent FIT group count.
                    shrink=ng/(ng+8);slope*=shrink;offset=my*shrink-slope*mx
                    self.local[c]=(slope,offset);self.model_bytes+=cost
        self.vocab_bytes=self.target_features.nbytes+sum(len(repr(t).encode())for t in self.target_paths)
    def _base(self,X):
        return np.column_stack(tuple(X[:,j*BLOCK:(j+1)*BLOCK]@W for j,W in enumerate(self.blocks)))
    def vector(self,x):
        X=np.asarray([features(t)for t in x]);p=(X@self.W if self.kind in ('global','orthogonal')else X@self.left@self.right if self.kind=='lowrank'else self._base(X))+self.b
        if self.local:
            for i,a in enumerate(x):
                z=self.local.get(a[:-1])
                if z is not None:p[i]+=p[i]*z[0]+z[1]
        return p
    def predict(self,x):
        P=self.vector(x);den=np.maximum(np.linalg.norm(P,axis=1),1e-12);S=(P@self.target_features.T)/den[:,None]/self.target_norm[None,:];best=S.argmax(1);out=[]
        for i,j in enumerate(best):
            v=S[i];lab=self.labels[j];second=np.max(np.where(self.labels==lab,-np.inf,v));second=second if np.isfinite(second)else -1.
            out.append(Candidate(str(lab),float(v[j]-second)))
        return out

def exact_names(x,vocab,normalized=False):
    by=defaultdict(set)
    for v in vocab:by[normalize_name(v)].add(v)
    out=[]
    for a in x:
        name=a[-1]
        if normalized and name and name not in vocab:
            c=by.get(normalize_name(name),())
            if len(c)==1:name=next(iter(c))
        out.append(Candidate(name or None,1. if name in vocab else .5 if name else 0.))
    return out

def majority(y,g,n):
    c=Counter();w=group_weights(g)
    for a,v in zip(y,w,strict=True):c[a[-1]]+=float(v)
    lab,conf=min(c.items(),key=lambda z:(-z[1],z[0]));return [Candidate(lab,conf)]*n

def calibrate(pred,y,g,*,min_groups=5,accuracy=.9):
    # One independent CAL policy. Select widest coverage from distinct
    # confidence thresholds, weighted per lineage group, never HELD tuning.
    g=np.asarray(g);known=np.asarray([bool(v)for v in y]);p=np.asarray([a.label or ''for a in pred]);s=np.asarray([a.confidence for a in pred]);w=group_weights(g);correct=p==np.asarray(y)
    thresholds=sorted(set(s[(p!='')&known]));best=None
    for t in thresholds:
        m=(s>=t)&(p!='')&known;mass=float(w[m].sum())
        if len(set(g[m]))>=min_groups and mass>0 and float(w[m&correct].sum()/mass)>=accuracy:
            best=float(t);break
    return best

def evaluate(pred,y,g,threshold):
    y=np.asarray(y);p=np.asarray([a.label or ''for a in pred]);s=np.asarray([a.confidence for a in pred]);g=np.asarray(g);w=group_weights(g)
    known=y!='';available=p!='';served=available&(s>=threshold)if threshold is not None else np.zeros(len(y),bool);correct=(p==y)&known
    def rate(m,n):
        return float(w[m].sum()/w[n].sum())if w[n].sum()else None
    return dict(rows=len(y),known_rows=int(known.sum()),missing_target_rows=int((~known).sum()),available_known=int((available&known).sum()),raw_correct=int(correct.sum()),raw_known_accuracy=rate(correct,known),served_known=int((served&known).sum()),served_correct=int((served&correct).sum()),served_known_coverage=rate(served&known,known),served_accuracy=rate(served&correct,served&known),served_missing=int((served&~known).sum()),served_groups=len(set(g[served&known])),threshold=threshold)

def _form(name):
    return bool(re.search(r'_[A-Z]+$',name)),bool(re.match(r'^Candidatus\s+',name,re.I))

def _transform(name,rule):
    # Pure lexical hypothesis: no assertion of alias or biological identity.
    if rule&1:name=re.sub(r'_[A-Z]+$','',name)
    if rule&2:name=re.sub(r'^Candidatus\s+','',name,flags=re.I)
    if rule&4 and not re.match(r'^Candidatus\s+',name,re.I):name='Candidatus '+name
    return name

class OpenLexicalTransfer:
    """FIT-selected naming convention over observable input form, including
    unseen target strings. No target dictionary or graph completion."""
    def __init__(self,x,y,g):
        self.rules={};g=np.asarray(g)
        for form in ((False,False),(False,True),(True,False),(True,True)):
            ix=np.asarray([bool(v[-1])and _form(v[-1])==form for v in x]);ng=len(set(g[ix]))
            if ng<5:self.rules[form]=(0,0.);continue
            X=[a[-1]for a,k in zip(x,ix,strict=True)if k];Y=[a[-1]for a,k in zip(y,ix,strict=True)if k];w=group_weights(g[ix]);scores=[]
            for rule in (0,1,2,3,4,5):scores.append((float(w@np.asarray([_transform(a,rule)==b for a,b in zip(X,Y,strict=True)])),rule))
            score,rule=min(scores,key=lambda a:(-a[0],a[1]));self.rules[form]=(rule,score*ng/(ng+5))
    def predict(self,x):
        out=[]
        for p in x:
            name=p[-1]
            if not name:out.append(Candidate(None,0.));continue
            rule,score=self.rules.get(_form(name),(0,0.));out.append(Candidate(_transform(name,rule),score))
        return out
    @property
    def logical_bytes(self):return len(self.rules)*(1+1+8)

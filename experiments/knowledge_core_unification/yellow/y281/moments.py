"""Fixed-subspace, source-owned incremental stable transition moments."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import struct
from threading import RLock
import numpy as np
from ..y276.bank import canonical
from ..y280.dynamics import contraction

def frozen(a):
    x=np.ascontiguousarray(a,dtype='<f8')
    return np.frombuffer(x.tobytes(),dtype='<f8').reshape(x.shape)
def H(b):return sha256(b).digest()
@dataclass(frozen=True,slots=True)
class Moment:
    n:int
    mx:np.ndarray
    mr:np.ndarray
    G:np.ndarray
    C:np.ndarray

def moments(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or x.shape!=y.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('finite paired events')
    r=y-x;mx=x.mean(0);mr=r.mean(0);a=x-mx;b=r-mr
    return Moment(len(x),frozen(mx),frozen(mr),frozen(a.T@a),frozen(a.T@b))
def combine(a,b):
    if a is None:return b
    if b is None:return a
    n=a.n+b.n;dx=b.mx-a.mx;dr=b.mr-a.mr;w=a.n*b.n/n
    return Moment(n,frozen(a.mx+dx*(b.n/n)),frozen(a.mr+dr*(b.n/n)),
                  frozen(a.G+b.G+w*np.outer(dx,dx)),frozen(a.C+b.C+w*np.outer(dx,dr)))

@dataclass(frozen=True,slots=True)
class Node:
    left:object
    right:object
    moment:object
    h:bytes
    entry:object=None

EMPTY=H(b'Y281-empty')
def digest(node):return EMPTY if node is None else node.h
def aggregate(node):return None if node is None else node.moment
def update(node,start,end,index,entry):
    if end-start==1:return entry
    mid=(start+end)//2;left=None if node is None else node.left;right=None if node is None else node.right
    if index<mid:left=update(left,start,mid,index,entry)
    else:right=update(right,mid,end,index,entry)
    return Node(left,right,combine(aggregate(left),aggregate(right)),H(b'Y281-branch'+digest(left)+digest(right)))

@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    A:np.ndarray
    b:np.ndarray
    count:int
    theta_pin:str
    ridge:float
    nonexpansive:bool

class TransitionMemory:
    """Fixed orthonormal Theta; mutable per-role source generation tree M.

    Slots are an explicit bounded registry. No reuse after tombstone; no native
    writes or proof of factual authority. Root changes only after staging succeeds.
    """
    def __init__(self,owner,role,theta,capacity=32):
        u=np.asarray(theta,float)
        if not isinstance(owner,str) or not owner or not isinstance(role,str) or not role or u.ndim!=2 or not 1<=u.shape[1]<=u.shape[0]<=1024 or not np.isfinite(u).all() or not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-10):raise ValueError('fixed orthonormal basis')
        if type(capacity) is not int or not 1<=capacity<=65536:raise ValueError('capacity')
        self._theta=frozen(u);self.owner=owner;self.role=role;self.capacity=1<<(capacity-1).bit_length();self.limit=capacity
        self._scope=H(b'Y281-scope'+canonical([owner,role,capacity])+self.theta.tobytes());self._tree=None;self._slots={};self._lineage={};self._lock=RLock();self._issued={}
    @property
    def theta(self):return self._theta
    @property
    def root(self):return H(self._scope+digest(self._tree)).hex()
    @property
    def theta_pin(self):return sha256(self.theta.tobytes()).hexdigest()
    def replace(self,source,revision,receipt,x,y,*,expected_root):
        with self._lock:
            if expected_root!=self.root:raise ValueError('stale root')
            if not isinstance(source,str) or not source or not isinstance(receipt,str) or not receipt or type(revision) is not int or revision<0:raise ValueError('source receipt')
            old=self._lineage.get(source);expected=0 if old is None else old[0]+1
            if revision!=expected:raise ValueError('source revision')
            slot=self._slots.get(source,len(self._slots))
            if slot>=self.limit:raise ValueError('source registry full')
            a=np.asarray(x,float);b=np.asarray(y,float)
            if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=self.theta.shape[0] or not 1<=len(a)<=1024 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('source frames')
            m=moments(a@self.theta,b@self.theta)
            meta=(source,revision,receipt,True)
            mb=canonical(meta);h=H(b'Y281-leaf'+struct.pack('>III',len(mb),*a.shape)+mb+np.asarray(a,dtype='<f8').tobytes()+np.asarray(b,dtype='<f8').tobytes())
            leaf=Node(None,None,m,h,meta);tree=update(self._tree,0,self.capacity,slot,leaf)
            self._tree=tree;self._slots[source]=slot;self._lineage[source]=(revision,receipt,True);self._issued.clear()
            return self.root
    def revoke(self,source,revision,receipt,*,expected_root):
        with self._lock:
            if expected_root!=self.root or self._lineage.get(source)!=(revision,receipt,True):raise ValueError('stale source')
            meta=(source,revision,receipt,False);leaf=Node(None,None,None,H(b'Y281-tomb'+canonical(meta)),meta)
            tree=update(self._tree,0,self.capacity,self._slots[source],leaf)
            self._tree=tree;self._lineage[source]=(revision,receipt,False);self._issued.clear();return self.root
    def compile(self,ridge,*,expected_root,nonexpansive=True):
        with self._lock:
            if expected_root!=self.root or not np.isfinite(ridge) or ridge<=0:raise ValueError('stale root / ridge')
            m=aggregate(self._tree)
            if m is None or m.n<2:raise ValueError('insufficient active observations')
            scale=max(float(np.trace(m.G)/m.n),1e-12)
            B=np.linalg.solve(m.G+ridge*scale*np.eye(len(m.mx)),m.C)
            A=np.eye(len(m.mx))+B
            if nonexpansive:A,_,_=contraction(A)
            b=m.mx+m.mr-m.mx@A
            p=Plan(self.root,frozen(A),frozen(b),m.n,self.theta_pin,float(ridge),bool(nonexpansive))
            self._issued[(p.ridge,p.nonexpansive)]=p
            if len(self._issued)>16:self._issued.pop(next(iter(self._issued)))
            return p
    def predict(self,x,plan,*,expected_root):
        with self._lock:
            if type(plan) is not Plan or expected_root!=self.root or plan.root!=self.root or plan.theta_pin!=self.theta_pin or self._issued.get((plan.ridge,plan.nonexpansive)) is not plan:raise ValueError('stale/unissued transition plan')
            q=np.asarray(x,float)
            if q.shape[-1]!=self.theta.shape[0] or not np.isfinite(q).all():raise ValueError('cue shape')
            z=q@self.theta
            return q+((z@plan.A+plan.b)-z)@self.theta.T

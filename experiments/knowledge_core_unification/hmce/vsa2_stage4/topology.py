"""Mutable sparse inter-dimensional operators, exact CSR payloads.
Theta is a frozen shared prior; M owns context residuals and source history.
A width is a real working vector size, not count of microzone slots.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json
import struct
import numpy as np
from ..vsa2_stage3.distributed import freeze, hashparts

W=512
LIMIT=.025
ROW_LIMIT=.15

@dataclass(frozen=True)
class SparseOp:
    nin:int
    nout:int
    ptr:np.ndarray
    idx:np.ndarray
    val:np.ndarray
    def __post_init__(self):
        p=np.asarray(self.ptr);i=np.asarray(self.idx);v=np.asarray(self.val)
        if not (type(self.nin) is int and type(self.nout) is int and 1<=self.nin<=512 and 1<=self.nout<=512 and p.shape==(self.nout+1,) and p.dtype.kind in 'iu'
                and i.ndim==v.ndim==1 and i.dtype.kind in 'iu' and len(i)==len(v)==p[-1]
                and p[0]==0 and np.all(np.diff(p.astype(int))>=0) and np.all((i>=0)&(i<self.nin))
                and np.isfinite(v).all()):
            raise ValueError('malformed CSR')
        if np.any(np.abs(v)>np.finfo(np.float32).max):raise ValueError('nonrepresentable CSR coefficient')
        for a,b in zip(p[:-1],p[1:]):
            if np.any(np.diff(i[a:b].astype(int))<=0):raise ValueError('ordered unique row entries')
        object.__setattr__(self,'ptr',freeze(p,'<u4'));object.__setattr__(self,'idx',freeze(i,'<u2'));object.__setattr__(self,'val',freeze(v,'<f4'))
    @classmethod
    def from_dense(cls,m,eps=1e-5):
        m=np.asarray(m,float)
        if m.ndim!=2 or not np.isfinite(m).all():raise ValueError('finite operator')
        y,x=np.nonzero(abs(m)>eps)
        ptr=np.r_[0,np.cumsum(np.bincount(y,minlength=m.shape[0]))]
        return cls(m.shape[1],m.shape[0],ptr,x,m[y,x])
    def dense(self):
        m=np.zeros((self.nout,self.nin),np.float32)
        m[np.repeat(np.arange(self.nout),np.diff(self.ptr)),self.idx]=self.val
        return m
    def crop(self,n):
        return SparseOp.from_dense(self.dense()[:n,:n])
    def apply(self,x,known=None):
        x=np.asarray(x,float)
        if x.shape!=(self.nin,) or not np.isfinite(x).all():raise ValueError('finite input width')
        k=np.ones(self.nin,bool) if known is None else np.asarray(known)
        if k.dtype!=bool or k.shape!=x.shape:raise ValueError('known mask')
        rows=np.repeat(np.arange(self.nout),np.diff(self.ptr))
        y=np.bincount(rows,weights=self.val*x[self.idx],minlength=self.nout)
        valid=np.bincount(rows,weights=(~k[self.idx]).astype(float),minlength=self.nout)==0
        y[~valid]=0.
        if not np.isfinite(y).all():raise ValueError('nonfinite sparse result')
        return y,valid
    @property
    def payload(self):
        return struct.pack('<4sHHI',b'S4OP',self.nin,self.nout,len(self.idx))+self.ptr.tobytes()+self.idx.tobytes()+self.val.tobytes()
    @classmethod
    def load(cls,raw):
        if type(raw) is not bytes or len(raw)<12:raise ValueError('bad payload')
        magic,ni,no,n=struct.unpack_from('<4sHHI',raw)
        if magic!=b'S4OP' or not(1<=ni<=512 and 1<=no<=512) or len(raw)!=12+4*(no+1)+6*n:raise ValueError('bad CSR length')
        a=12+4*(no+1);b=a+2*n
        obj=cls(ni,no,np.frombuffer(raw[12:a],'<u4'),np.frombuffer(raw[a:b],'<u2'),np.frombuffer(raw[b:],'<f4'))
        if obj.payload!=raw:raise ValueError('noncanonical data')
        return obj
    @property
    def pin(self):return sha256(self.payload).hexdigest()

def sparse_fit(x,y,k):
    """Orthogonal matching pursuit for all output rows, support discovered
    from input/output pairs only. No planted edge labels. Dense temporaries
    are offline fit work, not resident HT memory.
    """
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    if x.ndim!=2 or y.ndim!=2 or type(k) is not int or not 1<=k<=x.shape[1] or len(x)!=len(y) or len(x)<k+2 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('fit shapes')
    n,d=x.shape;o=y.shape[1];r=y.copy();cols=np.empty((o,0),int)
    xn=x/np.maximum(np.linalg.norm(x,axis=0),1e-12)
    for j in range(k):
        scores=abs(r.T@xn)
        if j:scores[np.arange(o)[:,None],cols]=-1.
        c=np.argmax(scores,axis=1);cols=np.column_stack([cols,c])
        a=np.moveaxis(x[:,cols],0,1) # output, sample, edges
        g=np.einsum('onk,onl->okl',a,a)+np.eye(j+1)*1e-8
        rhs=np.einsum('onk,no->ok',a,y)
        beta=np.linalg.solve(g,rhs[:,:,None])[:,:,0]
        r=y-np.einsum('onk,ok->no',a,beta)
    m=np.zeros((o,d));m[np.arange(o)[:,None],cols]=beta
    return SparseOp.from_dense(m,eps=3e-4)

def robust_sparse_fit(x,y,k):
    """Four-fold source-excluded residual influence. Fixed nonzero floor,
    no held/validation label used for weighting. A robust candidate is
    still evaluated at the same independent validation thresholds.
    """
    x=np.asarray(x,float);y=np.asarray(y,float);n=len(x);errors=np.empty(n)
    folds=np.arange(n)%4
    for fold in range(4):
        test=folds==fold;train=~test
        op=sparse_fit(x[train],y[train],k)
        errors[test]=np.mean((y[test]-x[test]@op.dense().T)**2,axis=1)
    center=float(np.median(errors));mad=float(np.median(abs(errors-center)))
    threshold=max(center+4*1.4826*mad,1e-8)
    weights=np.clip((threshold/np.maximum(errors,1e-12))**2,.02,1.)
    root=np.sqrt(weights)
    return sparse_fit(x*root[:,None],y*root[:,None],k),tuple(map(float,weights))

def risk(y,p):
    sq=np.mean((np.asarray(y)-p)**2,axis=0)
    den=np.mean(np.asarray(y)**2,axis=0)+1e-10
    return float(sq.sum()/den.sum()),float(np.quantile(sq/den,.95))

@dataclass(frozen=True)
class Evidence:
    context:str
    role:str
    group:str
    source:str
    partition:str
    x:np.ndarray
    y:np.ndarray
    origin:str='external'
    def __post_init__(self):
        if any(type(s)!=str or not s or len(s)>256 for s in (self.context,self.role,self.group,self.source)) or self.partition not in ('fit','validate'):
            raise ValueError('source metadata')
        x=np.asarray(self.x);y=np.asarray(self.y)
        if x.shape!=(W,) or y.shape!=(W,) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(x)>np.finfo(np.float32).max) or np.any(np.abs(y)>np.finfo(np.float32).max):raise ValueError('source vectors')
        object.__setattr__(self,'x',freeze(x,'<f4'));object.__setattr__(self,'y',freeze(y,'<f4'))
    @property
    def pin(self):return hashparts('hmce2.s4.event',self.context,self.role,self.group,self.source,self.partition,self.x,self.y,self.origin)

@dataclass(frozen=True)
class Theta:
    roles:tuple
    prior:tuple
    coarse:tuple=field(init=False,repr=False)
    def __post_init__(self):
        object.__setattr__(self,'roles',tuple(self.roles));object.__setattr__(self,'prior',tuple(self.prior))
        if not self.roles or any(type(r) is not str or not r for r in self.roles) or len(set(self.roles))!=len(self.roles) or len(self.roles)!=len(self.prior) or any(type(p) is not SparseOp or p.nin!=W or p.nout!=W for p in self.prior):raise ValueError('role topology')
        object.__setattr__(self,'coarse',tuple(p.crop(256) for p in self.prior))
    @property
    def pin(self):return hashparts('hmce2.s4.theta',self.roles,tuple(p.pin for p in self.prior))
    def get(self,role,width):return self.coarse[self.roles.index(role)] if width==256 else self.prior[self.roles.index(role)]

@dataclass(frozen=True)
class Layer:
    width:int
    residual:SparseOp
    loss:float
    worst95:float
    fit_pins:tuple
    validation_pins:tuple
    qualified:bool
    fit_weights:tuple=()
    @property
    def pin(self):return hashparts(self.width,self.residual.pin,self.loss,self.worst95,self.fit_pins,self.validation_pins,self.qualified,self.fit_weights)

@dataclass(frozen=True)
class Read:
    status:str
    width:int
    value:np.ndarray
    known:np.ndarray
    cue_known:np.ndarray
    support:tuple
    memory_pin:str
    factual_mask:np.ndarray
    execution_permitted:bool=False

class Memory:
    """Single owner. Declared groups, not authenticated testimony. Explicit
    transactions are atomic; each source contributes once. Inadequate or
    contradictory active evidence withholds a relation rather than retaining
    a stale old answer. Theta never changes.
    """
    def __init__(self,theta,contexts,*,readonly=False,robust=False):
        self.theta=theta;self.contexts=tuple(contexts);self.readonly=readonly;self.robust=bool(robust)
        if not self.contexts or len(set(self.contexts))!=len(self.contexts) or any(type(c) is not str or not c for c in self.contexts):raise ValueError("contexts")
        self.journal={};self.revoked=set();self.active={};self.layers={}
    @property
    def pin(self):
        return hashparts(self.theta.pin,self.contexts,self.robust,tuple(sorted(self.journal)),tuple(sorted(self.revoked)),
                         tuple((k,v.pin) for k,v in sorted(self.layers.items())))
    def _fit(self,rows,role,width):
        f=[r for r in rows if r.partition=='fit'];v=[r for r in rows if r.partition=='validate']
        if len(f)<24 or len(v)<12:return None
        x=np.stack([r.x[:width] for r in f]);y=np.stack([r.y[:width] for r in f])
        z=np.stack([r.x[:width] for r in v]);t=np.stack([r.y[:width] for r in v])
        base=self.theta.get(role,width)
        # Shared prior learned separately; adapt sparse context residual in M.
        target=y-x@base.dense().T
        delta,weights=robust_sparse_fit(x,target,3) if self.robust else (sparse_fit(x,target,3),())
        loss,worst=risk(t,z@(base.dense()+delta.dense()).T)
        return Layer(width,delta,loss,worst,tuple(r.pin for r in f),tuple(r.pin for r in v),loss<=LIMIT and worst<=ROW_LIMIT,weights)
    def transact(self,adds=(),revokes=()):
        if self.readonly:return False
        adds=tuple(adds);revokes=tuple(revokes)
        if any(type(e) is not Evidence or e.origin!='external' or e.context not in self.contexts or e.role not in self.theta.roles for e in adds):
            return False
        if len(set(revokes))!=len(revokes) or any(p not in self.journal or p in self.revoked for p in revokes):return False
        known_source={(e.context,e.role,e.source) for e in self.journal.values()}
        known_group={(e.context,e.role,e.group) for e in self.journal.values()}
        raw={hashparts(e.context,e.role,e.x,e.y) for e in self.journal.values()}
        for e in adds:
            s=(e.context,e.role,e.source);g=(e.context,e.role,e.group);p=hashparts(e.context,e.role,e.x,e.y)
            if s in known_source or g in known_group or p in raw:return False
            known_source.add(s);known_group.add(g);raw.add(p)
        touched={(e.context,e.role) for e in adds}|{(self.journal[p].context,self.journal[p].role) for p in revokes}
        journal=dict(self.journal);journal.update((e.pin,e) for e in adds);revoked=self.revoked|set(revokes)
        active={k:set(v) for k,v in self.active.items()}
        for p in revokes:
            e=journal[p];active[e.context,e.role].remove(p)
        for e in adds:active.setdefault((e.context,e.role),set()).add(e.pin)
        layers=dict(self.layers)
        for c,r in sorted(touched):
            rows=[journal[p] for p in sorted(active.get((c,r),()))]
            for w in (256,512):
                l=self._fit(rows,r,w)
                if l is None:layers.pop((c,r,w),None)
                else:layers[c,r,w]=l
        self.journal,self.revoked,self.active,self.layers=journal,revoked,active,layers
        return True
    def read(self,x,known,context,role,*,full=False,force_width=None):
        x=np.asarray(x,float);k=np.asarray(known)
        if x.shape!=(W,) or k.shape!=(W,) or k.dtype!=bool or not np.isfinite(x).all() or np.any(x[~k]!=0):
            raise ValueError('explicit masked state required')
        if force_width not in (None,256,512):raise ValueError("unsupported width")
        widths=(force_width,) if force_width else (512,) if full else (256,512)
        val=np.zeros(W);mask=np.zeros(W,bool);support=();status='unqualified_or_unknown'
        for w in widths:
            l=self.layers.get((context,role,w))
            if l is None or not l.qualified:continue
            if not k[:w].all():
                status='missing_observation';continue
            y0,k0=self.theta.get(role,w).apply(x[:w],k[:w]);y1,k1=l.residual.apply(x[:w],k[:w])
            mask[:w]=k0&k1;val[:w]=(y0+y1)*mask[:w];support=l.fit_pins+l.validation_pins
            return Read('inferred',w,freeze(val,'<f4'),freeze(mask,bool),freeze(k,bool),support,self.pin,freeze(np.zeros(W,bool),bool))
        return Read(status,0,freeze(val,'<f4'),freeze(mask,bool),freeze(k,bool),support,self.pin,freeze(np.zeros(W,bool),bool))
    def compose(self,x,known,context,roles,*,full=True):
        trace=[]
        for r in roles:
            rd=self.read(x,known,context,r,full=full);trace.append(rd)
            if rd.status!='inferred':break
            x,known=rd.value,rd.known
        return tuple(trace)
    def operator_bytes(self):
        return sum(len(op.payload) for op in self.theta.prior+self.theta.coarse)+sum(len(l.residual.payload) for l in self.layers.values())
    def payload(self,*,direct=None):
        # Canonical checkpoint receipt: enough for reconstructing active model
        # and audits; resident index overhead and offline fit work not counted.
        ops={k:l.residual for k,l in self.layers.items()} if direct is None else direct
        if set(ops)!=set(self.layers):raise ValueError('incomplete comparator')
        meta=json.dumps(dict(theta=self.theta.pin,contexts=self.contexts,robust=self.robust,events=[(p,e.context,e.role,e.group,e.source,e.partition,p in self.revoked) for p,e in sorted(self.journal.items())],
              layers=[(k,l.loss,l.worst95,l.fit_pins,l.validation_pins,l.qualified,l.fit_weights,len(ops[k].payload)) for k,l in sorted(self.layers.items())]),
              sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        return len(meta).to_bytes(8,'little')+meta+b''.join(op.payload for _,op in sorted(ops.items()))+b''.join(e.x.tobytes()+e.y.tobytes() for _,e in sorted(self.journal.items()))

    @classmethod
    def from_payload(cls,theta,raw):
        """Cold reconstruct with independently recomputed source-qualified
        operators. Strict canonical bytes, no pickle, no hidden target table.
        Theta is separately frozen and pinned. Numerical reproducibility only
        promised for the qualified software/CPU environment.
        """
        if type(raw) is not bytes or not 8<len(raw)<64*(1<<20):raise ValueError('bad payload size')
        n=int.from_bytes(raw[:8],'little')
        if not 0<n<=len(raw)-8:raise ValueError('bad metadata size')
        meta=json.loads(raw[8:8+n])
        if set(meta)!={'theta','contexts','robust','events','layers'} or meta['theta']!=theta.pin:raise ValueError('wrong theta/schema')
        if type(meta['robust']) is not bool:raise ValueError('robust flag')
        m=cls(theta,tuple(meta['contexts']),robust=meta['robust']);offset=8+n
        for row in meta['layers']:
            size=row[-1]
            if type(size) is not int or size<=0 or offset+size>len(raw):raise ValueError('bad sparse block')
            SparseOp.load(raw[offset:offset+size]);offset+=size
        if len(raw)-offset!=len(meta['events'])*W*8:raise ValueError('bad journal size')
        records=[];rev=[]
        for row in meta['events']:
            if len(row)!=7 or type(row[-1]) is not bool:raise ValueError('bad event')
            pin,c,r,g,s,p,v=row
            x=np.frombuffer(raw[offset:offset+W*4],'<f4');offset+=W*4
            y=np.frombuffer(raw[offset:offset+W*4],'<f4');offset+=W*4
            e=Evidence(c,r,g,s,p,x,y)
            if e.pin!=pin:raise ValueError('bad evidence pin')
            records.append(e)
            if v:rev.append(pin)
        if not m.transact(records) or not m.transact(revokes=rev) or m.payload()!=raw:
            raise ValueError('inconsistent checkpoint')
        return m

"""Owner-local sparse PA bank, staged only after consumed native credit.

Reference protocol: a trusted evaluator/owner hook issues credit. This is not a
runtime security sandbox. Commit is serialized and changes only local A, not
organism physiology. Native caller must commit after successful native learn.
"""
from dataclasses import dataclass
from hashlib import sha256
import math, threading, secrets
import numpy as np
from ..purple_vsa2_retention_admission_p347.gate import digest,pin
VOCAB=50257

def col_norm(raw):
    x=np.frombuffer(raw,dtype="<f4").astype(np.float64)
    return float(x@x)

@dataclass(frozen=True)
class Snapshot:
    owner:str
    generation:int
    cols:tuple
    norm2:float
    sha:str
    def dense(self, width):
        out=np.zeros((width,VOCAB),dtype="<f4")
        for i,b in self.cols:out[:,i]=np.frombuffer(b,dtype="<f4")
        return out

@dataclass(frozen=True)
class Credit:
    owner:str
    generation:int
    source:str
    phase:int
    target:int
    rival:int
    feature:tuple
    margin:float
    gain:float
    serial:str

@dataclass(frozen=True)
class Proposal:
    owner:str
    generation:int
    source:str
    tau:float
    before:str
    after:str
    clipped:bool
    serial:str

class Bank:
    def __init__(self, owner, width=8, cap=24., margin=4.):
        self.owner=pin(owner)
        if type(width)is not int or width<=0 or type(cap)not in (int,float) or not math.isfinite(cap) or cap<=0 or type(margin)not in (int,float) or not math.isfinite(margin) or margin<=0:raise ValueError("invalid bank")
        self.width=width;self.cap=float(cap);self.margin=float(margin)
        self._lock=threading.RLock();self._cols={};self._generation=0;self._norm2=0.;self._issued=None;self._prepared=None
    def snapshot(self):
        with self._lock:
            rows=tuple(sorted(self._cols.items()))
            return Snapshot(self.owner,self._generation,rows,self._norm2,digest([self.owner,self._generation,[(i,b.hex())for i,b in rows]]))
    def issue(self,*,owner,expected,source,phase,target,rival,feature,score_margin,native_gain):
        """Trusted owner callback only: grant from already consumed native credit.
        The outer native hook is responsible for target and score provenance.
        """
        with self._lock:
            s=self.snapshot()
            if owner!=self.owner or expected!=s.sha or self._issued is not None or self._prepared is not None:raise ValueError("foreign, stale or outstanding credit")
            pin(source)
            if type(phase)is not int or phase not in (0,1) or type(target)is not int or type(rival)is not int or not(0<=target<VOCAB and 0<=rival<VOCAB) or target==rival:raise ValueError("bad native target/phase")
            if type(feature) not in (tuple,list) or any(type(v)not in (int,float) or not math.isfinite(v) or abs(v)>1.0 for v in feature):
                raise ValueError("untyped or nonfinite native feature")
            x=np.asarray(feature,dtype="<f4")
            if x.shape!=(self.width,) or not np.isfinite(x).all() or not np.any(x) or not math.isfinite(float(np.dot(x.astype(np.float64),x.astype(np.float64)))) or float(np.max(np.abs(x)))>1.0 or type(score_margin)not in (int,float) or type(native_gain)not in (int,float) or not math.isfinite(score_margin) or not math.isfinite(native_gain) or native_gain<0:raise ValueError("bad native feature/gain")
            c=Credit(self.owner,s.generation,source,phase,target,rival,tuple(map(float,x)),float(score_margin),float(native_gain),secrets.token_hex(16))
            self._issued=c
            return c
    def prepare(self,credit,*,expected):
        with self._lock:
            s=self.snapshot()
            if credit is not self._issued or credit is None or expected!=s.sha or credit.generation!=s.generation or self._prepared is not None:raise ValueError("not issued or stale credit")
            x=np.asarray(credit.feature,dtype="<f4")
            tau=min(12.*credit.gain,max(0.,self.margin-credit.margin)/(2.*max(float(x@x),1e-12)))
            if not math.isfinite(tau):
                raise ValueError("nonfinite local step")
            with np.errstate(over="ignore",invalid="ignore"):
                delta=np.float32(tau)*x
            if not np.isfinite(delta).all():
                raise ValueError("unrepresentable local step")
            candidate=dict(self._cols);norm2=s.norm2
            for i,sign in ((credit.target,1),(credit.rival,-1)):
                old=candidate.get(i,b"\x00"*(self.width*4));norm2-=col_norm(old)
                y=np.frombuffer(old,dtype="<f4").copy()
                with np.errstate(over="ignore",invalid="ignore"):
                    if sign==1:y+=delta
                    else:y-=delta
                if not np.isfinite(y).all():
                    raise ValueError("nonfinite local column")
                raw=y.tobytes()
                if np.any(y):candidate[i]=raw;norm2+=col_norm(raw)
                else:candidate.pop(i,None)
            if not math.isfinite(norm2) or norm2 < -1e-7:raise ValueError("invalid candidate norm")
            norm2=max(0.,norm2);clipped=False
            # Recompute canonical FP64 near capacity to avoid incremental
            # cancellation changing the clipping decision.
            if norm2>=self.cap*self.cap*(1.-1e-9):
                norm2=math.fsum(col_norm(v)for _,v in sorted(candidate.items()))
                if norm2>self.cap*self.cap:
                    scale=np.float32(self.cap/math.sqrt(norm2))
                    candidate={i:(np.frombuffer(v,dtype="<f4")*scale).tobytes()for i,v in candidate.items()}
                    norm2=math.fsum(col_norm(v)for _,v in sorted(candidate.items()));clipped=True
            next_sha=digest([self.owner,s.generation+1,[(i,b.hex())for i,b in sorted(candidate.items())]])
            p=Proposal(self.owner,s.generation,credit.source,tau,s.sha,next_sha,clipped,credit.serial)
            self._prepared=(p,candidate,norm2)
            return p
    def preview(self,proposal):
        """Read-only proposed sparse contents; not published or scoreable."""
        with self._lock:
            if self._prepared is None or self._prepared[0] is not proposal:
                raise ValueError("unissued preview")
            p,cols,norm2=self._prepared
            return Snapshot(self.owner,p.generation+1,tuple(sorted(cols.items())),norm2,p.after)
    def restore(self,snapshot,*,expected):
        """Recover only a separately authenticated local checkpoint in an empty bank."""
        with self._lock:
            current=self.snapshot()
            if type(snapshot)is not Snapshot or snapshot.owner!=self.owner or current.sha!=expected or current.generation!=0 or current.cols or self._issued is not None:
                raise ValueError("invalid restore ownership or nonempty bank")
            if type(snapshot.generation)is not int or snapshot.generation<0 or type(snapshot.cols)is not tuple:
                raise ValueError("invalid restore generation")
            last=-1
            for i,raw in snapshot.cols:
                if type(i)is not int or not last<i<VOCAB or type(raw)is not bytes or len(raw)!=self.width*4:
                    raise ValueError("invalid restored column")
                x=np.frombuffer(raw,dtype="<f4")
                if not np.isfinite(x).all() or not np.any(x):raise ValueError("invalid restored values")
                last=i
            sha=digest([self.owner,snapshot.generation,[(i,b.hex())for i,b in snapshot.cols]])
            norm2=math.fsum(col_norm(b)for _,b in snapshot.cols)
            if snapshot.sha!=sha or not math.isfinite(snapshot.norm2) or not math.isclose(snapshot.norm2,norm2,abs_tol=1e-8,rel_tol=1e-9) or norm2>self.cap*self.cap*(1.+1e-6):
                raise ValueError("restored content/norm mismatch")
            self._cols=dict(snapshot.cols);self._generation=snapshot.generation;self._norm2=snapshot.norm2
            return self.snapshot()
    def commit(self,proposal,*,expected):
        with self._lock:
            if self._prepared is None or self._prepared[0] is not proposal or expected!=self.snapshot().sha:
                raise ValueError("foreign, stale or unprepared publication")
            p,cols,norm2=self._prepared
            self._cols=cols;self._norm2=norm2;self._generation+=1;self._prepared=None;self._issued=None
            s=self.snapshot()
            assert s.sha==p.after
            return s
    def abort(self,credit):
        with self._lock:
            if credit is None or credit is not self._issued:raise ValueError("foreign abort")
            self._prepared=None;self._issued=None
    def score(self,base,feature):
        with self._lock:
            with np.errstate(over="ignore",invalid="ignore"):
                base=np.asarray(base,dtype="<f4");x=np.asarray(feature,dtype="<f4")
            if base.shape!=(VOCAB,)or x.shape!=(self.width,)or not np.isfinite(base).all()or not np.isfinite(x).all() or np.max(np.abs(x),initial=0.)>1.:raise ValueError("invalid score input")
            result=base.copy()
            if self._cols:
                idx=np.array(sorted(self._cols),dtype=np.int64)
                values=np.stack([np.frombuffer(self._cols[i],dtype="<f4")for i in idx],axis=1)
                with np.errstate(over="ignore",invalid="ignore"):
                    result[idx]+=x@values
            if not np.isfinite(result).all():
                raise ValueError("nonfinite local score")
            return result

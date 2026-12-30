"""Small split-conformal prototype readout, diagnostic no source authorization."""
import math,hashlib
from dataclasses import dataclass
import numpy as np
from osc_recognition import require,normalize
MODES=('absolute','ratio','discount')
def nonconformity(sim,mode):
 require(mode in MODES and np.isfinite(sim).all()and np.all((sim>=0)&(sim<=1)),'normalized similarities');d=np.sum(sim,axis=-1,keepdims=True)
 if mode=='absolute':return -sim
 if mode=='ratio':return -np.divide(sim,d,out=np.zeros_like(sim),where=d>0)
 return -np.divide(sim*sim,d,out=np.zeros_like(sim),where=d>0)
def quantile(scores,alpha):
 x=np.asarray(scores,dtype=np.float64);require(x.ndim==1 and len(x)>0 and np.isfinite(x).all()and type(alpha)in (float,int)and 0<alpha<1,'split calibration');k=math.ceil((len(x)+1)*(1-alpha));return math.inf if k>len(x)else float(np.sort(x)[k-1])
@dataclass(frozen=True,slots=True)
class Prediction:
 status:str
 candidates:tuple
 execution_permitted:bool=False
class PrototypeConformal:
 def __init__(self,x,y,fit_keys,cal_x,cal_y,cal_keys,owner,mode,alpha):
  x=np.asarray(x,dtype=np.float64);cx=np.asarray(cal_x,dtype=np.float64);require(x.ndim==cx.ndim==2 and x.shape[1]==cx.shape[1]and len(x)==len(y)==len(fit_keys)and len(cx)==len(cal_y)==len(cal_keys)and len(set(fit_keys))==len(fit_keys)and len(set(cal_keys))==len(cal_keys)and not set(fit_keys)&set(cal_keys),'source-disjoint fit/cal');require(type(owner)is str and owner and mode in MODES,'owner/source model');self.owner=owner;self.mode=mode;self.alpha=alpha;self.classes=tuple(sorted(set(y)));require(set(cal_y)<=set(self.classes)and len(self.classes)>1,'calibration class inventory');z=normalize(x);self._prototypes=np.stack([normalize(z[np.array(y)==k].sum(axis=0))for k in self.classes]);self._prototypes.setflags(write=False);self.model_sha=hashlib.sha256(self._prototypes.tobytes()).hexdigest();sc=self.scores(cx);idx=[self.classes.index(k)for k in cal_y];self.threshold=quantile(sc[np.arange(len(cx)),idx],alpha);self.n_cal=len(cx)
 def scores(self,x):
  z=normalize(np.asarray(x,dtype=np.float64));s=np.clip((1+z@self._prototypes.T)*.5,0,1);return nonconformity(s,self.mode)
 def shadow(self,x):
  z=self.scores(x);require(z.ndim==1,'one query');return tuple(k for k,a in zip(self.classes,z)if a<=self.threshold)
 def predict(self,x,owner,source_current):
  require(type(source_current)is bool,'source authority status');
  if owner!=self.owner:return Prediction('stale_model',())
  if not source_current:return Prediction('unqualified_source',())
  if not np.any(x):return Prediction('eventless',())
  c=self.shadow(x);return Prediction('singleton'if len(c)==1 else 'ambiguous'if c else 'empty',c)

"""Independent recurrent 4-bit event-opportunity g model.
Learn physical event transitions on FIT owners only; CAL temperature;
forecast exact finite-state joint path per column, unknown cross-column
correlation uses Fréchet lower bound. No factual h or teacher input.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json,math
import numpy as np
WINDOWS=(8,16,24);STATES=np.arange(16);BITS=((STATES[:,None]>>np.arange(4)[None,:])&1).astype(float);NEXT0=(2*STATES)%16;NEXT1=NEXT0+1

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def exogenous(row,z,t,mode):
 p=row['pre'];c=np.r_[p['atp'],p['ado'],p['load'],p['global_ado']].astype(float);assert c.shape==(7,) and np.isfinite(c).all() and np.all(c>=0)
 context=int(row['context']);assert 0<=context<4 and z in (0,1) and 0<=t<24
 # Current owner chemistry only, never future ATP/ADO frames. Physical phase
 # index and explicit query class known before any forecast.
 return np.r_[c,np.eye(4)[context],np.eye(2)[z],np.eye(8)[t%8],t/24.]

def state_of(history,z):
 h=np.asarray(history);assert h.shape==(8,2) and h.dtype==bool
 return sum(int(v)<<i for i,v in enumerate(h[-4:,z][::-1]))

def rows(panels,mode):
 # Actual past events drive local recurrent state; only FIT/CAL labels used.
 X=[];Y=[]
 for p in panels:
  for r in p['rows']:
   op=np.asarray(r['events'],bool);assert op.shape==(24,2)
   for z in range(2):
    s=state_of(r['history'],z)
    for t in range(24):
     x=exogenous(r,z,t,mode);X.append(np.r_[x,BITS[s]] if mode=='recurrent' else x);y=int(op[t,z]);Y.append(y);s=int(NEXT1[s] if y else NEXT0[s])
 return np.stack(X),np.asarray(Y,float)

@dataclass(frozen=True)
class Forecast:
 mode:str;mean:tuple;scale:tuple;weights:tuple;temperature:float;fit_owners:tuple;cal_owners:tuple;identity:str
 def probabilities(self,row,z):
  x=[]
  for t in range(24):
   e=exogenous(row,z,t,self.mode);x.append(np.c_[np.broadcast_to(e,(16,len(e))),BITS] if self.mode=='recurrent' else np.broadcast_to(e,(16,len(e))))
  X=np.stack(x);v=(X-np.asarray(self.mean))/np.asarray(self.scale);l=(v@np.asarray(self.weights[1:])+self.weights[0])/self.temperature;return sigmoid(l)

def fit(fit_panels,cal_panels,mode,alpha=4.):
 if mode not in ('recurrent','chem_phase'):raise ValueError('explicit forecast mode')
 fids=tuple(p['seed'] for p in fit_panels);cids=tuple(p['seed'] for p in cal_panels)
 if not fids or not cids or len(set(fids))!=len(fids) or len(set(cids))!=len(cids) or set(fids)&set(cids) or any(p['cohort']!='fit' for p in fit_panels) or any(p['cohort']!='cal' for p in cal_panels):raise ValueError('owner-disjoint FIT/CAL')
 X,y=rows(fit_panels,mode);mu=X.mean(0);sd=np.maximum(X.std(0),1e-3);Z=np.c_[np.ones(len(X)),(X-mu)/sd];R=np.eye(Z.shape[1])*alpha;R[0,0]=1e-8;w=np.zeros(Z.shape[1]);
 for _ in range(30):
  p=sigmoid(Z@w);grad=Z.T@(p-y)+R@w;H=(Z.T*(p*(1-p)))@Z+R;step=np.linalg.solve(H,grad);w-=step
  if np.linalg.norm(step)<1e-8:break
 Xc,yc=rows(cal_panels,mode);l=np.c_[np.ones(len(Xc)),(Xc-mu)/sd]@w
 def loss(T):return float(np.mean(np.logaddexp(0,l/T)-yc*l/T))
 T=min(np.exp2(np.linspace(-2,2,41)),key=lambda t:(loss(t),abs(math.log(t)),t));payload=[mode,mu.tolist(),sd.tolist(),w.tolist(),float(T),fids,cids];return Forecast(mode,tuple(mu),tuple(sd),tuple(w),float(T),fids,cids,_hash(payload))

def path_prob(probs,state,selected):
 """Probability all named slots fire in fitted 4-bit Markov model, not an
 empirical guarantee. Nonselected slots are marginalized (not forced)."""
 p=np.asarray(probs,float);sel=set(selected);dist=np.zeros(16);dist[state]=1.
 for t in range(p.shape[0]):
  new=np.bincount(NEXT1,dist*p[t],minlength=16)
  if t not in sel:new+=np.bincount(NEXT0,dist*(1-p[t]),minlength=16)
  dist=new
 return float(dist.sum())

def best_slots(probs,state,k):
 # Exact search over non-overlapping selected time indices; vectorized dynamic
 # path propagation over all candidate subsets, no independence assumption.
 if type(k) is not int or not 1<=k<=4 or len(probs)<k:raise ValueError('bounded slot count')
 sets=np.asarray(tuple(combinations(range(len(probs)),k)),dtype=int);n=len(sets);dist=np.zeros((n,16));dist[:,state]=1.
 for t,p in enumerate(probs):
  hit=np.any(sets==t,axis=1);one=dist*p[None,:];zero=dist*(1-p[None,:]);zero[hit]=0;new=np.zeros_like(dist)
  # NEXT0/1 each merge state s and s+8. State here stores recent LSB.
  new[:,0::2]=zero[:,:8]+zero[:,8:];new[:,1::2]=one[:,:8]+one[:,8:];dist=new
 scores=dist.sum(1);i=int(np.argmax(scores));return tuple(map(int,sets[i])),float(scores[i])

def actions(model,row,needs):
 if len(needs)!=2 or any(type(k) is not int or not 1<=k<=4 for k in needs):raise ValueError('explicit physical slots per column')
 p=row['pre'];safe=p['phase']=='awake' and min(p['atp'])>=.25 and max(*p['ado'],p['global_ado'])<=.75
 if not safe:return ()
 forecasts=[model.probabilities(row,z) for z in range(2)];states=[state_of(row['history'],z) for z in range(2)];out=[]
 for length in WINDOWS:
  a,b=(best_slots(forecasts[z][:length],states[z],needs[z]) for z in range(2));out.append(dict(horizon=length,slots=(a[0],b[0]),model_prob=(a[1],b[1]),lower_joint=max(0.,a[1]+b[1]-1.)))
 return tuple(out)

def success(row,action):return action is not None and all(np.asarray(row['events'],bool)[list(s),z].all() for z,s in enumerate(action['slots']))

def choose(actionset,threshold):
 if not 0<=threshold<=1:raise ValueError('bounded threshold')
 return next((a for a in actionset if a['lower_joint']>=threshold),None)

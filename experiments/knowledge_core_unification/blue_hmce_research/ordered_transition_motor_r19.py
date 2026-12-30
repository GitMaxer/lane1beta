"""R19 bounded source-only low-rank event transition and native motor carrier.
No native owner, output, teacher, target-token, learned phase or logit API.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
DIM=64;RIDGE=.10;RANKS=(1,2);TOL=2e-6

def require(c,m):
 if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def hex64(x):return type(x)is str and len(x)==64 and all(y in '0123456789abcdef'for y in x)
def raw(x):
 a=np.asarray(x,dtype='<f4');require(a.shape==(DIM,)and np.isfinite(a).all(),'finite FP32 native64');return a.tobytes()
def vec(b):
 require(type(b)is bytes and len(b)==DIM*4,'exact immutable native64 bytes');a=np.frombuffer(b,dtype='<f4').astype(np.float64);require(np.isfinite(a).all()and abs(float(np.linalg.norm(a))-1)<TOL,'actual nonzero unit native64');return a

def native_motor(b):
 x=np.roll(vec(b),1);return raw(x/np.linalg.norm(x))
@dataclass(frozen=True)
class PairEvidence:
 group:str;split:str;owner_sha:str;ledger_sha:str;keys:tuple;raw_sources:tuple;poles:tuple;motors:tuple;rows:tuple;observation_receipts:tuple
 def __post_init__(self):
  require(type(self.group)is str and bool(self.group) and self.split in ('fit','cal','heldout') and hex64(self.owner_sha) and hex64(self.ledger_sha),'explicit source group/split and actual owner/ledger receipt');require(type(self.keys)is tuple and len(self.keys)==2 and all(hex64(x)for x in self.keys)and self.keys==tuple(sorted(set(self.keys))),'two stable distinct event key SHA identities');require(type(self.raw_sources)is tuple and len(self.raw_sources)==2 and all(hex64(x)for x in self.raw_sources)and self.raw_sources[0]!=self.raw_sources[1],'two genuine opposite literal source receipts');require(type(self.rows)is tuple and len(self.rows)==2 and all(type(x)is int and x>=0 for x in self.rows)and self.rows[0]!=self.rows[1],'two distinct actual admitted source row IDs');require(type(self.observation_receipts)is tuple and len(self.observation_receipts)==2 and all(hex64(x)for x in self.observation_receipts),'immutable source observation hashes');require(type(self.poles)is tuple and type(self.motors)is tuple and len(self.poles)==len(self.motors)==2,'two exact source pole and actual native motor receipts');v=[vec(x)for x in self.poles];m=[vec(x)for x in self.motors];require(np.linalg.norm(v[0]-v[1])>1e-5,'nondegenerate observed event transition');require(all(np.linalg.norm(m[i]-np.roll(v[i],1))<=TOL for i in range(2)),'actual motor is native roll+normalize of same event pole')
 @property
 def digest(self):return sha(canon(dict(group=self.group,split=self.split,owner_sha=self.owner_sha,ledger_sha=self.ledger_sha,keys=self.keys,raw_sources=self.raw_sources,rows=self.rows,observations=self.observation_receipts,poles=[sha(x)for x in self.poles],motors=[sha(x)for x in self.motors])))
 def rows_directional(self):
  a,b=(vec(x)for x in self.poles);return ((a,b-a),(b,a-b))

def validate_inventory(pairs):
 p=tuple(pairs);require(p and all(type(x)is PairEvidence for x in p)and len({(x.owner_sha,x.ledger_sha)for x in p})==1,'exact same-owner source evidence collection');require(len({x.group for x in p})==len(p)and len({k for x in p for k in x.keys})==2*len(p)and len({s for x in p for s in x.raw_sources})==2*len(p)and len({r for x in p for r in x.rows})==2*len(p)and len({s for x in p for s in x.observation_receipts})==2*len(p),'source group/event/row/occurrence split disjoint');return p

@dataclass(frozen=True)
class LowRank:
 rank:int;left:bytes;right:bytes;fit_groups:tuple;fit_evidence:tuple;deranged:bool;cap:float;digest:str
 def __post_init__(self):
  require(type(self.rank)is int and self.rank in RANKS and type(self.left)is bytes and len(self.left)==8*DIM*self.rank and type(self.right)is bytes and len(self.right)==8*self.rank*DIM and len(self.fit_groups)>=2 and len(set(self.fit_groups))==len(self.fit_groups)and len(self.fit_evidence)==len(self.fit_groups) and type(self.deranged)is bool and math.isfinite(self.cap)and self.cap>0,'bounded immutable source-only low-rank fit');require(np.isfinite(np.frombuffer(self.left,dtype='<f8')).all()and np.isfinite(np.frombuffer(self.right,dtype='<f8')).all(),'finite actual bounded low rank factors');require(self.digest==sha(canon(dict(rank=self.rank,left=sha(self.left),right=sha(self.right),fit_groups=self.fit_groups,fit_evidence=self.fit_evidence,deranged=self.deranged,cap=self.cap))),'exact low-rank fit digest')
 def matrix(self):return np.frombuffer(self.left,dtype='<f8').reshape(DIM,self.rank),np.frombuffer(self.right,dtype='<f8').reshape(self.rank,DIM)
 @property
 def deployed_parameters(self):return 2*DIM*self.rank
 def predict(self,x):
  require(isinstance(x,np.ndarray)and x.shape==(DIM,)and np.isfinite(x).all()and abs(float(np.linalg.norm(x))-1)<TOL,'actual first observed unit pole only');l,r=self.matrix();y=(x@l)@r;n=float(np.linalg.norm(y));return y*min(1.,self.cap/n)if n>1e-12 else y

def fit(fit_pairs,rank,deranged=False):
 p=validate_inventory(fit_pairs);require(all(x.split=='fit'for x in p)and len(p)>=2 and type(rank)is int and rank in RANKS and rank<=len(p),'FIT-only independent group support and fixed rank');require(type(deranged)is bool,'explicit source-deranged control');g=tuple(sorted(p,key=lambda q:q.group));X=np.stack([x for q in g for x,d in q.rows_directional()]);D=np.stack([d for q in g for x,d in q.rows_directional()]);cap=1.25*max(float(np.linalg.norm(y))for y in D)
 # Deterministic cyclic source-group target derangement, both directed rows retained.
 Y=np.concatenate([D[2*((i+1)%len(g)):2*((i+1)%len(g))+2]for i in range(len(g))],axis=0)if deranged else D
 # No intercept, no fitted transition target from outside actual observed source vectors.
 # 2 actual directed rows per group → equal group weights; ridge scaled by N.
 n=len(X);B=X.T@np.linalg.solve(X@X.T+n*RIDGE*np.eye(n),Y);U,s,V=np.linalg.svd(B,full_matrices=False);require(s[0]>1e-12 and sum(s>s[0]*1e-10)>=rank,'insufficient genuine source transition rank')
 l=(U[:,:rank]*s[:rank]).astype('<f8').tobytes();r=V[:rank].astype('<f8').tobytes();groups=tuple(q.group for q in g);evidence=tuple(q.digest for q in g);d=sha(canon(dict(rank=rank,left=sha(l),right=sha(r),fit_groups=groups,fit_evidence=evidence,deranged=deranged,cap=cap)));return LowRank(rank,l,r,groups,evidence,deranged,cap,d)

def metrics(model,pair):
 require(type(pair)is PairEvidence,'actual source pair evidence');dr=[];num=den=0.
 for i,(x,d)in enumerate(pair.rows_directional()):
  y=model.predict(x)if model is not None else np.zeros(DIM);n=float(np.linalg.norm(y));nd=float(np.linalg.norm(d));co=float(y@d/(n*nd))if n>1e-12 else None;er=float(np.linalg.norm(y-d)**2);num+=er;den+=nd**2;dr.append(dict(ordinal=i,direction_cosine=co,predicted_norm=n,observed_norm=nd,normalized_sq_error=er/nd**2,predicted_sha=sha(y.astype('<f8').tobytes())))
 return dict(group=pair.group,split=pair.split,source_digest=pair.digest,normalized_sq_error=num/den,directions=dr)

@dataclass(frozen=True)
class Calibration:
 accepted:bool;rank:int|None;theta:float|None;owner_sha:str;ledger_sha:str;fit_groups:tuple;cal_groups:tuple;fit_evidence:tuple;cal_evidence:tuple;known_event_keys:tuple;known_raw_sources:tuple;known_rows:tuple;known_observations:tuple;models:tuple;report:tuple;pin:str
 def payload(self):return dict(accepted=self.accepted,rank=self.rank,theta=self.theta,owner_sha=self.owner_sha,ledger_sha=self.ledger_sha,fit_groups=self.fit_groups,cal_groups=self.cal_groups,fit_evidence=self.fit_evidence,cal_evidence=self.cal_evidence,known_event_keys=self.known_event_keys,known_raw_sources=self.known_raw_sources,known_rows=self.known_rows,known_observations=self.known_observations,models=[(x.digest,y.digest)for x,y in self.models],report=self.report)
 def verify(self):require(self.pin==sha(canon(self.payload())),'immutable source calibration and model pins')

def calibrate(fit_pairs,cal_pairs):
 require(all(x.split=='fit'for x in fit_pairs)and all(x.split=='cal'for x in cal_pairs),'explicit genuine FIT/CAL partition; no held/wrong partition');p=validate_inventory(tuple(fit_pairs)+tuple(cal_pairs));f=tuple(x for x in p if x.split=='fit');c=tuple(x for x in p if x.split=='cal');require(len(f)==len(fit_pairs)>=2 and len(c)==len(cal_pairs)>=2 and len(f)+len(c)==len(p),'only disjoint FIT and CAL inputs, held forbidden');res=[];models=[];eligible=[]
 for r in RANKS:
  try:
   m=fit(f,r);s=fit(f,r,True);a=[metrics(m,q)for q in c];b=[metrics(s,q)for q in c];z=[]
   for x,y in zip(a,b):
    good=x['normalized_sq_error']<=.90 and x['normalized_sq_error']<=y['normalized_sq_error']-.10 and all(d['direction_cosine']is not None and d['direction_cosine']>=.25 for d in x['directions']);z.append(dict(group=x['group'],gate=good,adaptive=x,deranged=y,zero=metrics(None,next(q for q in c if q.group==x['group']))))
   ok=all(x['gate']for x in z);risk=float(np.mean([x['normalized_sq_error']for x in a]));res.append(dict(rank=r,accepted=ok,mean_cal_risk=risk,groups=z,deployed_parameters=m.deployed_parameters,model_sha=m.digest,deranged_model_sha=s.digest));models.append((m,s))
   if ok:eligible.append((risk,r))
  except (ValueError,np.linalg.LinAlgError)as e:res.append(dict(rank=r,accepted=False,reason=str(e)))
 angles=[math.acos(float(np.clip(vec(q.motors[0])@vec(q.motors[1])/(np.linalg.norm(vec(q.motors[0]))*np.linalg.norm(vec(q.motors[1]))),-1,1)))for q in c];theta=min(.12,.25*float(np.median(angles)));accepted=bool(eligible and theta>=.03 and math.isfinite(theta));rank=min(r for risk,r in eligible if risk<=min(x for x,_ in eligible)+1e-12)if accepted else None
 kwargs=dict(accepted=accepted,rank=rank,theta=theta if theta>=.03 else None,owner_sha=p[0].owner_sha,ledger_sha=p[0].ledger_sha,fit_groups=tuple(q.group for q in f),cal_groups=tuple(q.group for q in c),fit_evidence=tuple(q.digest for q in f),cal_evidence=tuple(q.digest for q in c),known_event_keys=tuple(k for q in p for k in q.keys),known_raw_sources=tuple(k for q in p for k in q.raw_sources),known_rows=tuple(k for q in p for k in q.rows),known_observations=tuple(k for q in p for k in q.observation_receipts),models=tuple(models),report=tuple(res));z=Calibration(**kwargs,pin='');return Calibration(**kwargs,pin=sha(canon(z.payload())))

def tangent(base,direction,theta):
 b=vec(base);n=float(np.linalg.norm(b));u=b/n;d=np.asarray(direction,dtype=np.float64);require(d.shape==(DIM,)and np.isfinite(d).all()and math.isfinite(theta)and .03<=theta<=.12,'bounded source motor tangent');d=d-(d@u)*u;dn=float(np.linalg.norm(d));require(dn>1e-8,'degenerate ordered source tangent');z=raw(n*(math.cos(theta)*u+math.sin(theta)*d/dn));v=vec(z);co=float(np.clip((b@v)/(n*np.linalg.norm(v)),-1,1));require(abs(math.acos(co)-theta)<=TOL and abs(np.linalg.norm(v)-n)<=TOL,'represented motor norm and exact angle');return z

def represented(base,z):
 b,v=vec(base),vec(z);return dict(angle=math.acos(float(np.clip((b@v)/(np.linalg.norm(b)*np.linalg.norm(v)),-1,1))),norm=float(np.linalg.norm(v)),norm_error=abs(float(np.linalg.norm(b))-float(np.linalg.norm(v))),sha=sha(z))
def cos_pair(z):a,b=(vec(x)for x in z);return float(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))

def pair_separation_sham(bases,adaptive,deranged_dirs):
 # Householder transformation fixes span of BOTH native base motors, maps
 # first candidate complement toward source-deranged predictor complement,
 # hence preserves both base angles and common pair cosine.
 B=np.stack([vec(x)for x in bases],axis=1);Q,_=np.linalg.qr(B);require(np.linalg.matrix_rank(B)==2,'distinct native pair motor plane');comp=lambda x:x-Q@(Q.T@x);x=comp(vec(adaptive[0]));y=comp(np.asarray(deranged_dirs[0],dtype=np.float64));nx=np.linalg.norm(x);ny=np.linalg.norm(y);require(nx>1e-8 and ny>1e-8,'degenerate complementary direction; no independent matched sham');h=x/nx-y/ny;hn=np.linalg.norm(h);require(hn>1e-6,'adaptive and source-deranged complement identical');h=h/hn;out=tuple(raw((z:=vec(v))-2*h*(h@z))for v in adaptive);require(any(a!=b for a,b in zip(out,adaptive)),'represented matched sham is distinct');require(abs(cos_pair(out)-cos_pair(adaptive))<=TOL and all(abs(represented(b,a)['angle']-represented(b,z)['angle'])<=TOL and abs(represented(b,a)['norm']-represented(b,z)['norm'])<=TOL for b,a,z in zip(bases,adaptive,out)),'exact represented pair separation each angle/norm match');return out,dict(pair_cosine=cos_pair(out),reflection_axis_sha=sha(h.astype('<f8').tobytes()),distinct=True)

def geometry(cal,pair):
 require(type(cal)is Calibration and type(pair)is PairEvidence,'exact source geometry contract');cal.verify();require(pair.owner_sha==cal.owner_sha and pair.ledger_sha==cal.ledger_sha,'same exact owner-bound source ledger, no foreign reuse');
 if pair.group in cal.fit_groups+cal.cal_groups:require(pair.digest in cal.fit_evidence+cal.cal_evidence,'no changed enrolled source pair')
 else:require(pair.split=='heldout'and not(set(pair.keys)&set(cal.known_event_keys)or set(pair.raw_sources)&set(cal.known_raw_sources)or set(pair.rows)&set(cal.known_rows)or set(pair.observation_receipts)&set(cal.known_observations)),'genuine disjoint held source/row/event evidence only')
 before=pair.digest;bases=pair.motors[::-1];poles=pair.poles;dirs=[np.roll(d,1)for _,d in pair.rows_directional()];out=dict(group=pair.group,split=pair.split,source_digest=before,pole_sha=[sha(x)for x in poles],native_base_sha=[sha(x)for x in bases],native_pair_cosine=cos_pair(bases),fixed=None,adaptive=None,deranged=None,strong_sham=None,adaptive_activated=False,refused=[])
 if cal.theta is not None:
  try:
   fixed=tuple(tangent(b,d,cal.theta)for b,d in zip(bases,dirs));out['fixed']=dict(motors=[x.hex()for x in fixed],pair_cosine=cos_pair(fixed),represented=[represented(b,z)for b,z in zip(bases,fixed)])
  except ValueError as e:out['refused'].append('fixed: '+str(e))
 if not cal.accepted:out['refused'].append('adaptive: independent source predictive CAL gate not qualified');out['adaptive_fallback_exact_native']=True;require(pair.digest==before,'immutable source identity anchors');return out
 m,s=next((x,y)for x,y in cal.models if x.rank==cal.rank);dd=[np.roll(m.predict(x),1)for x,_ in pair.rows_directional()];sh=[np.roll(s.predict(x),1)for x,_ in pair.rows_directional()]
 try:
  adc=tuple(tangent(b,d,cal.theta)for b,d in zip(bases,dd));sham=tuple(tangent(b,d,cal.theta)for b,d in zip(bases,sh));strict,diag=pair_separation_sham(bases,adc,sh);out['adaptive']=dict(motors=[x.hex()for x in adc],pair_cosine=cos_pair(adc),represented=[represented(b,z)for b,z in zip(bases,adc)]);out['deranged']=dict(motors=[x.hex()for x in sham],pair_cosine=cos_pair(sham),represented=[represented(b,z)for b,z in zip(bases,sham)]);out['strong_sham']=dict(motors=[x.hex()for x in strict],represented=[represented(b,z)for b,z in zip(bases,strict)],**diag);out['adaptive_activated']=True
 except ValueError as e:out['refused'].append('adaptive/sham: '+str(e));out['adaptive_fallback_exact_native']=True
 require(pair.digest==before,'immutable source identity anchors');return out

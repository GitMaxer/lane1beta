"""V20 source-only identity anchor + adaptive shared role bridge, detached component.

Uses actual native pre-cleanup 64D sensory vectors during declared TRAIN
observations. The supplied literal source role/reference is not acquired
knowledge; no hidden label, teacher, prefix, score or output enters geometry.
All learning is local to this temporary source chart, no native W/row write.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,math,numpy as np,torch
ANGLE=.35
MODES=('factorized_fixed','factorized_adaptive','factorized_deranged')
ROLES=('sender','recipient')
MIX=.25
IDENTITY_FRACTION=.75

def require(ok,msg):
 if not ok:raise RuntimeError(msg)

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def unit(x):
 a=np.asarray(x,dtype=np.float64);n=float(np.linalg.norm(a));require(a.shape==(64,)and np.isfinite(a).all()and n>1e-12,'finite nonzero source direction');return a/n

def anchor(key):
 b=hashlib.sha256(canonical(key)).digest();bits=np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:64].astype(np.float64);return (2*bits-1)/8.

def valid_key(k):
 return type(k) is tuple and len(k)==3 and k[0]=='observed_badge_role'and k[1]in ROLES and isinstance(k[2],str)and k[2].isascii()and k[2].isalpha()and 1<=len(k[2])<=16

def hash_array(a):return sha(np.ascontiguousarray(a,dtype='<f8').tobytes())

def source_chart_keys(sources,parse_key):
 """Only train literal source role/reference keys, no teacher cases or labels."""
 out=[]
 for s in sources:
  if s.split!='train':continue
  k=parse_key(s);require(valid_key(k),'exact train literal source key');out.append(k)
 known=tuple(sorted(set(k[2]for k in out)));require(len(out)==8 and len(known)==4 and set(out)=={('observed_badge_role',role,ref)for role in ROLES for ref in known},'balanced eight literal train role/ref keys');return known

class Chart:
 """Identity anchor immutable; bounded shared role direction from observed q.

 Fixed arm observes identical statistics passively but uses base role axis.
 Deranged arm uses bijective shuffled refs/role for the observation only,
 requested observed actual identity/role remains true for transport. Neither
 chart nor sham consumes answer labels. All modes allocate same arrays and
 run identical finite statistic update/role-estimation algorithm.
 """
 def __init__(self,known,mode):
  require(type(known)is tuple and len(known)==4 and tuple(sorted(set(known)))==known and all(valid_key(('observed_badge_role','sender',x))for x in known),'exact fixed train identity roster')
  require(mode in MODES,'explicit chart arm');self.known=known;self.mode=mode
  self._anchors=np.stack([anchor(('stable_identity',ref))for ref in known]);self._anchors.setflags(write=False)
  basis,r=np.linalg.qr(self._anchors.T,mode='reduced');require(np.linalg.matrix_rank(r)==4,'independent identity chart');self._basis=basis;self._basis.setflags(write=False)
  self._role0=unit(self._remove_identity(anchor(('stable_role_axis','sender_minus_recipient'))));self._role0.setflags(write=False)
  self._sum=np.zeros((4,2,64),dtype=np.float64);self._count=np.zeros((4,2),dtype=np.int64);self._role=self._role0.copy();self._observed=0
 @property
 def mode_name(self):return self.mode
 def _remove_identity(self,v):return v-self._basis@(self._basis.T@v)
 def _identity(self,ref):return self._anchors[self.known.index(ref)]
 def digest(self):return sha(canonical(dict(known=self.known,mode=self.mode,anchor_sha=hash_array(self._anchors),basis_sha=hash_array(self._basis),base_sha=hash_array(self._role0),role_sha=hash_array(self._role),means_sha=hash_array(self._sum),count=self._count.tolist(),observed=self._observed)))
 def summary(self):return dict(mode=self.mode,known=list(self.known),counts=self._count.tolist(),observed=self._observed,complete_identities=int(((self._count>0).all(axis=1)).sum()),identity_sha=hash_array(self._anchors),base_role_sha=hash_array(self._role0),adapted_role_sha=hash_array(self._role),role_cosine=float(np.clip(self._role@self._role0,-1,1)),role_identity_overlap=float(np.max(np.abs(self._anchors@self._role))),stat_parameters=int(self._sum.size),stat_counters=int(self._count.size),state_sha=self.digest())
 def _index(self,key):return self.known.index(key[2]),ROLES.index(key[1])
 def observe(self,q,key,*,training):
  require(training is True and valid_key(key)and key[2]in self.known,'actual TRAIN known source observation only')
  require(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=='cpu'and q.shape==(64,)and bool(torch.isfinite(q).all()),'actual native64 finite observation')
  x=unit(q.detach().numpy());i,j=self._index(key)
  if self.mode=='factorized_deranged':
   # Bijective role×identity reassignment: rotate identities and reverse role
   # on alternating observed identities. Balanced exposure/capacity unchanged.
   j=j^(i%2);i=(i+1)%4
  self._sum[i,j]+=x;self._count[i,j]+=1;self._observed+=1
  paired=(self._count>0).all(axis=1);d=[]
  for k in range(4):
   if paired[k]:d.append(self._sum[k,0]/self._count[k,0]-self._sum[k,1]/self._count[k,1])
  if d:
   v=self._remove_identity(np.mean(d,axis=0));n=float(np.linalg.norm(v))
   # Refuse uncertain/zero role signal rather than amplify numerical noise.
   if n>1e-6:
    self._role=unit((1-MIX)*self._role0+MIX*unit(v))
  return dict(observation_index=self._observed,observed_key=list(key),assigned_ref=self.known[i],assigned_role=ROLES[j],q_sha=sha(q.detach().contiguous().numpy().tobytes()),state=self.summary())
 def direction(self,key):
  require(valid_key(key),'observed literal role/reference key')
  if key[2] not in self.known:return None
  a=self._identity(key[2]);axis=self._role0 if self.mode=='factorized_fixed'else self._role;sign=1. if key[1]=='sender'else -1.
  require(abs(float(a@axis))<1e-10,'role bridge cannot overwrite identity coordinate')
  h=unit(math.sqrt(IDENTITY_FRACTION)*a+sign*math.sqrt(1-IDENTITY_FRACTION)*axis)
  require(abs(float(h@a)-math.sqrt(IDENTITY_FRACTION))<1e-10,'stable identity anchor projection')
  return h
 def transport(self,q,key,*,training=False):
  require(type(training)is bool and valid_key(key)and isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=='cpu'and q.shape==(64,)and bool(torch.isfinite(q).all()),'actual literal finite CPU native64')
  before=self.digest();a=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(a));obs=None
  if key[2]not in self.known:
   require(not training,'foreign TRAIN source refused');return q,dict(status='unknown_no_chart',angle=0.,state_before=before,state_after=before,observation=None,identity_authority=False)
  if n<=1e-12:return q,dict(status='zero_no_cue',angle=0.,state_before=before,state_after=before,observation=None,identity_authority=True)
  # A failed candidate must not leak partly updated chart statistics.
  backup=(self._sum.copy(),self._count.copy(),self._role.copy(),self._observed) if training else None
  try:
   if training:obs=self.observe(q,key,training=True)
   u=a/n;d=self.direction(key);t=d-(d@u)*u;tn=float(np.linalg.norm(t));require(tn>1e-8,'degenerate actual native chart tangent (refuse, not target adjustment)')
   y=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t/tn)).astype(np.float32);z=y.astype(np.float64);nn=float(np.linalg.norm(z));angle=math.acos(float(np.clip((z@u)/nn,-1,1)))
   require(abs(nn/n-1)<2e-6 and abs(angle-ANGLE)<2e-6,'exact represented same native norm and angle');after=self.digest();require(training or before==after,'held/read chart state must not change')
   return torch.from_numpy(y),dict(status='transported',angle=angle,norm_before=n,norm_after=nn,anchor_sha=hash_array(d),identity_anchor_sha=hash_array(self._identity(key[2])),state_before=before,state_after=after,observation=obs,identity_authority=True,chart=self.summary())
  except BaseException:
   if backup is not None:self._sum,self._count,self._role,self._observed=backup
   require(self.digest()==before,'failed transport must restore chart exactly')
   raise

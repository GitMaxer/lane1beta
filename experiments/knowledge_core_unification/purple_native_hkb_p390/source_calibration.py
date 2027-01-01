"""Frozen source-only Θ calibration with per-class current HKB provenance."""
from dataclasses import dataclass,asdict
import hashlib,json,math,re
from typing import Callable,Iterable,Sequence

def _canonical(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
def _pin(x):return hashlib.sha256(_canonical(x).encode()).hexdigest()
def _tuple(x):
 if isinstance(x,(tuple,list)):return tuple(_tuple(y)for y in x)
 return x

def _sha(x):return isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x) is not None
def _valid(r):
 groups=r.get('groups',());pins=r.get('pins',())
 return (r.get('status')=='observed' and r.get('geometry')=='recovered' and
         r.get('identity')=='sensor' and r.get('value') in ('low','high') and
         len(set(groups))>=2 and _sha(r.get('proof')) and _sha(r.get('request_sha')) and
         len(pins)>=2 and all(isinstance(p,(tuple,list))and len(p)==5 and _sha(p[3])and _sha(p[4])for p in pins) and
         {p[2]for p in pins}==set(groups) and _sha(r.get('generation')))

def _norm(v):return math.sqrt(math.fsum(x*x for x in v))
def _vector(v):
 out=tuple(float(x)for x in v)
 if len(out)!=64 or not all(math.isfinite(x)for x in out) or abs(_norm(out)-1.)>1e-5:
  raise ValueError('vectorizer must produce finite native unit 64D source code')
 return out
@dataclass(frozen=True)
class Exemplar:
 subject:str
 context:str
 source_phrase:str
 value:str
 request_sha:str
 proof:str
 source_pins:tuple
 fit_generation:str
 vector:tuple[float,...]
@dataclass(frozen=True)
class Calibration:
 width:int
 exemplars:tuple[Exemplar,...]
 prototypes:tuple[tuple[str,tuple[float,...]],...]
 @property
 def fingerprint(self):return _pin(asdict(self))

def fit(memory,fixtures:Iterable[tuple[str,str,str]],vectorize:Callable[[str],Sequence[float]])->Calibration:
 """Class correspondence derives only from observed HKB source field values."""
 fixtures=tuple(sorted(fixtures));keys=[(s,c)for s,c,p in fixtures]
 if len(keys)!=len(set(keys)) or any(not isinstance(p,str)or not p.strip()for s,c,p in fixtures):
  raise ValueError('duplicate exemplar address or invalid source phrase')
 examples=[];by={}
 for subject,context,phrase in fixtures:
  r=memory.read(subject,context)
  if not _valid(r):raise ValueError('calibration source lacks current observed geometry')
  v=_vector(vectorize(phrase));value=r['value']
  e=Exemplar(subject,context,phrase,value,r['request_sha'],r['proof'],_tuple(r['pins']),r['generation'],v)
  examples.append(e);by.setdefault(value,[]).append(v)
 if set(by)!={'low','high'}:raise ValueError('both independently evidenced domain classes required')
 return Calibration(memory.width,tuple(examples),_prototypes(by))

def _prototypes(by):
 if set(by)!={'low','high'}:raise ValueError('both independently evidenced domain classes required')
 out=[]
 for value,vs in sorted(by.items()):
  vs=tuple(_vector(v)for v in vs)
  if len(vs)==1:proto=vs[0] # preserve exact normalized native float bytes
  else:
   mean=tuple(math.fsum(v[i]for v in vs)/len(vs)for i in range(64));n=_norm(mean)
   if n<1e-8:raise ValueError('incompatible antipodal exemplars')
   proto=tuple(x/n for x in mean)
  out.append((value,proto))
 return tuple(out)

@dataclass(frozen=True)
class CueRead:
 status:str
 value:str|None
 vector:tuple[float,...]|None
 target_proof:str|None
 target_request_sha:str|None
 current_generation:str|None
 theta_sha:str
 calibration_proofs:tuple[str,...]
 execution_permitted:bool=False

def read(memory,theta:Calibration,subject:str,context:str,*,expected_theta_sha:str,uncertain=False)->CueRead:
 """Read-only cue descriptor; no native or external execution authorized."""
 if memory.width!=theta.width:raise ValueError('source memory width differs')
 # Caller keeps the trusted pin issued at fit time, not one recomputed
 # from a possibly replaced operator. This is a read descriptor, not auth.
 if not _sha(expected_theta_sha) or theta.fingerprint!=expected_theta_sha:raise ValueError('frozen operator pin mismatch')
 if not theta.exemplars or len({(e.subject,e.context)for e in theta.exemplars})!=len(theta.exemplars):
  raise ValueError('invalid calibration')
 by={}
 for e in theta.exemplars:by.setdefault(e.value,[]).append(e.vector)
 if theta.prototypes!=_prototypes(by):raise ValueError('prototype does not match calibrated source vectors')
 target=memory.read(subject,context,uncertain=uncertain)
 def refused(status):return CueRead(status,None,None,target.get('proof'),target.get('request_sha'),target.get('generation'),theta.fingerprint,())
 if uncertain or not _valid(target):return refused('target_source_not_authorized')
 value=target['value'];cal=tuple(e for e in theta.exemplars if e.value==value)
 prototypes=dict(theta.prototypes)
 if not cal or value not in prototypes:return refused('calibration_class_missing')
 for e in cal:
  r=memory.read(e.subject,e.context)
  if (not _valid(r) or r['value']!=e.value or r['proof']!=e.proof or
      r['request_sha']!=e.request_sha or _tuple(r['pins'])!=e.source_pins):
   return refused('calibration_source_stale')
  # Different unrelated page generation is allowed, but both reads must
  # attest the same *current* M generation; not mixed evidence epochs.
  if r['generation']!=target['generation']:return refused('calibration_generation_mismatch')
 return CueRead('current_source_geometry_cue',value,prototypes[value],target['proof'],target['request_sha'],target['generation'],theta.fingerprint,tuple(e.proof for e in cal))

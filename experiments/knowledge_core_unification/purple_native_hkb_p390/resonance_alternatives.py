"""Read-only alternative source resonance envelope; never average or silently select."""
from dataclasses import dataclass,field,asdict
import hashlib,json
from .source_calibration import Exemplar,_valid,_vector,_tuple,_sha,_pin

def _live(memory):
 m=memory.interface.gate.issued.memory
 if not(m.current() and m.content_current()):raise ValueError('HKB M not current')
 return m.epoch,m.generation

def _valid_flat(r):
 groups=r.get('groups',());pins=r.get('pins',())
 return (r.get('status')=='observed' and r.get('identity')=='sensor' and r.get('geometry')=='exact_flat_field'and r.get('value')in('high','low')and len(set(groups))>=2 and len(pins)>=2 and all(isinstance(p,(list,tuple))and len(p)==5 and _sha(p[3])and _sha(p[4])for p in pins)and {p[2]for p in pins}==set(groups)and _sha(r.get('request_sha'))and _sha(r.get('generation')))

def _id(exemplar):return _pin(asdict(exemplar))
@dataclass(frozen=True)
class Alternatives:
 width:int
 owner_namespace:str
 fit_epoch:int
 fit_generation:str
 exemplars:tuple[Exemplar,...]
 _owner:object=field(repr=False,compare=False)
 @property
 def fingerprint(self):
  return _pin(dict(width=self.width,owner_namespace=self.owner_namespace,fit_epoch=self.fit_epoch,fit_generation=self.fit_generation,exemplars=[asdict(x)for x in self.exemplars]))

def fit(memory,fixtures,vectorize):
 fixtures=tuple(sorted(fixtures));keys=[(s,c)for s,c,p in fixtures]
 if not fixtures or len(keys)!=len(set(keys)) or any(not isinstance(p,str)or not p.strip()for s,c,p in fixtures):raise ValueError('invalid declared calibration roster')
 epoch,generation=_live(memory);examples=[]
 for s,c,p in fixtures:
  r=memory.read(s,c)
  if not _valid(r) or r['epoch']!=epoch or r['generation']!=generation:raise ValueError('declared competitor absent or not current')
  examples.append(Exemplar(s,c,p,r['value'],r['request_sha'],r['proof'],_tuple(r['pins']),generation,_vector(vectorize(p))))
 if _live(memory)!=(epoch,generation):raise ValueError('source epoch changed during fit')
 if {e.value for e in examples}!={'high','low'}:raise ValueError('both independently evidenced domain classes required')
 return Alternatives(memory.width,memory.owner._owner.namespace,epoch,generation,tuple(examples),memory.owner)

def read(memory,theta:Alternatives,subject,context,*,expected_theta_sha,flat=False,uncertain=False):
 if memory.owner is not theta._owner or memory.owner._owner.namespace!=theta.owner_namespace or memory.width!=theta.width:raise ValueError('foreign source owner/width')
 if not _sha(expected_theta_sha)or theta.fingerprint!=expected_theta_sha:raise ValueError('frozen alternative operator pin mismatch')
 epoch,generation=_live(memory)
 valid=_valid_flat if flat else _valid
 target=memory.read(subject,context,flat=flat,uncertain=uncertain)
 def output(status,*,value=None,alternatives=(),roster=(),current_competitors=(),unresolved=(),selected=None,vector=None):
  assert _live(memory)==(epoch,generation)
  return dict(status=status,value=value,alternatives=tuple(alternatives),roster=tuple(roster),roster_sha=_pin([epoch,generation,roster])if roster else None,current_competitors=tuple(current_competitors),unresolved_roster=tuple(unresolved),selected=selected,selected_vector=vector,epoch=epoch,generation=generation,theta_sha=theta.fingerprint,target_request_sha=target.get('request_sha'),target_proof=target.get('proof'),source_authority=False,execution_permitted=False)
 if uncertain or not valid(target)or target['epoch']!=epoch or target['generation']!=generation:return output('target_source_not_authorized')
 value=target['value'];alternatives=[];roster=[];current=[];unresolved=[]
 for e in theta.exemplars:
  r=memory.read(e.subject,e.context,flat=flat)
  ident=_id(e)
  good=valid(r)and r['epoch']==epoch and r['generation']==generation
  if not good:unresolved.append(ident)
  if good and r['value']==value:current.append(ident)
  stable=good and r['value']==e.value and _tuple(r['pins'])==e.source_pins and r['request_sha']==e.request_sha and (flat or r['proof']==e.proof)
  entry=dict(id=ident,source=e.subject,context=e.context,source_phrase=e.source_phrase,original_value=e.value,fit_generation=e.fit_generation,fit_proof=e.proof,fit_pins=e.source_pins,current_value=r.get('value')if good else None,current_status=r.get('status'),current_geometry=r.get('geometry'),current_proof=r.get('proof'),current_pins=r.get('pins'),current_request_sha=r.get('request_sha'),current_generation=r.get('generation'),current_epoch=r.get('epoch'),current_stable=stable)
  roster.append(entry)
  if e.value==value:alternatives.append(entry|dict(vector=e.vector))
 original=[a['id']for a in alternatives]
 opts=dict(value=value,alternatives=alternatives,roster=roster,current_competitors=current,unresolved=unresolved)
 if unresolved:return output('calibration_roster_unresolved',**opts)
 if set(current)!=set(original):return output('calibration_roster_changed',**opts)
 if any(not a['current_stable']for a in alternatives):return output('calibration_source_stale',**opts)
 if len(alternatives)!=1:return output('separate_current_resonances' if alternatives else 'calibration_class_missing',**opts)
 a=alternatives[0];return output('unique_current_resonance',selected=a['id'],vector=a['vector'],**opts)

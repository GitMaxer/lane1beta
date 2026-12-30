"""Current input-role ambiguity guard, actual UKC/WitnessFabric only.
No router constructor/restore or native owner; exact source methods.
"""
import ast,copy,hashlib,types,unittest,asyncio,os,threading
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from knowledge_core import KnowledgeCore,Cue,Evidence
from witness_fabric import Witness,WitnessEvent
from semantic_atlas import _id
from semantic_genome import digest
P=Path(__file__).with_name('bridge.py');b=P.read_bytes()
assert hashlib.sha256(b).hexdigest()=='b93cdee1d61c890fd23ab8498c7cfa531763811a2bfc891d33b114abd0dc65f9'
tree=ast.parse(b.decode());source_binding=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='SourceBinding');mm=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='SourceBoundRouting');names={'_binding_pin','_check','_invalidate'};methods=[n for n in mm.body if isinstance(n,ast.FunctionDef)and n.name in names];owner_fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_owner');ps=dict(dataclass=dataclass,Cue=Cue,Witness=Witness,_id=_id,digest=digest,MAX_WITNESSES=8,MAX_CURRENT_WITNESSES=64,asyncio=asyncio,os=os,threading=threading);exec(compile(ast.Module(body=[source_binding,owner_fn,*methods],type_ignores=[]),str(P),'exec'),ps);SourceBinding=ps['SourceBinding'];strict=ps['_binding_pin']
class Tests(unittest.TestCase):
 def fixture(self):
  core=KnowledgeCore(('agent','context','object'))
  for i,name in enumerate(('cue','place','partner','rival','other-partner')):
   v=np.zeros(64);v[i]=1;core.add_anchor(name,v)
  roles=(('agent','cue'),('context','place'),('object','partner'))
  def witness(tag,occ,roles):return core.observe(Evidence('scope',tag,occ,tag,tag+'-group',-1,'append',roles))
  ws=tuple(witness('source'+str(i),'occ',roles)for i in range(2));bind=[]
  for role,identity in roles[:2]:
   refs=tuple((f'query-{role}-{i}',f'query-group{i}')for i in range(2))
   for e,g in refs:core.observe_cue('scope','query',role,identity,e,g)
   bind.append(SourceBinding(Cue(role,identity,refs,'query'),'occ',ws))
  receiver=types.SimpleNamespace(_core=core,scope='scope',epoch=core.epochs.get('scope',0),input_roles=('agent','context'))
  return core,tuple(bind),receiver,witness
 def test_exact_valid_and_forged_current_objects(self):
  c,b,r,w=self.fixture();self.assertIsInstance(strict(r,b),str);fake=SourceBinding(b[0].cue,'occ',tuple(copy.copy(x)for x in b[0].witnesses))
  with self.assertRaises(ValueError):strict(r,(fake,b[1]))
 def test_actual_current_conflicting_input_role_counterexample(self):
  c,b,r,w=self.fixture();w('contradiction','occ',(('agent','rival'),('context','place'),('object','partner')));r.epoch=c.epochs['scope']
  # A fresh scope must still refuse contradictory current positive evidence.
  with self.assertRaisesRegex(ValueError,'conflicting current input-role'):strict(r,b)
 def test_other_participant_conflict_not_target_lookup(self):
  c,b,r,w=self.fixture();w('object-variant','occ',(('agent','cue'),('context','place'),('object','other-partner')));r.epoch=c.epochs['scope']
  self.assertIsInstance(strict(r,b),str) # source-only roles remain exact
 def test_cross_occurrence_join_not_authenticated(self):
  c,b,r,w=self.fixture();roles=(('agent','cue'),('context','place'),('object','other-partner'));ws=tuple(w('other'+str(i),'other-occ',roles)for i in range(2));r.epoch=c.epochs['scope']
  mixed=(b[0],SourceBinding(b[1].cue,'other-occ',ws));self.assertIsInstance(strict(r,mixed),str)
  self.assertNotEqual(strict(r,mixed),strict(r,b)) # digest distinguishes them, no joint occurrence proof
 def test_historical_direct_witness_add_quarantines_even_without_epoch_change(self):
  c,b,r,w=self.fixture();r._owner=ps['_owner']();r._quarantined=False;r._pending=None;r._router=types.SimpleNamespace(pending=None);r._binding_pin=lambda values:strict(r,values);r._invalidate=lambda:ps['_invalidate'](r);r._historical=[(b,strict(r,b))]
  # Actual WitnessFabric mutation bypasses KnowledgeCore epoch, as existing
  # bridge tests cover for retractions, but selected agreeing objects stay.
  claims=(('agent',c.anchors.index('rival')),('context',c.anchors.index('place')),('object',c.anchors.index('partner')),('__polarity__',1))
  c.witnesses.apply(WitnessEvent('scope','direct','occ','direct-w','direct-group',-1,'append',claims));self.assertEqual(c.epochs['scope'],r.epoch)
  with self.assertRaisesRegex(ValueError,'source dependency revoked'):ps['_check'](r)
  self.assertTrue(r._quarantined)
 def test_current_inventory_cap_and_selected_index_integrity(self):
  c,b,r,w=self.fixture();roles=(('agent','cue'),('context','place'),('object','partner'))
  for i in range(63):w('extra'+str(i),'occ',roles)
  r.epoch=c.epochs['scope']
  with self.assertRaisesRegex(ValueError,'bounded current'):strict(r,b)
  c,b,r,w=self.fixture();c.witnesses.by_subject['scope','occ'].remove(b[0].witnesses[0].witness)
  with self.assertRaisesRegex(ValueError,'bounded current'):strict(r,b)
if __name__=='__main__':unittest.main()

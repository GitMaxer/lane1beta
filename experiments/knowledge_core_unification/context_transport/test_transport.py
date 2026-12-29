import ast, math, unittest, types
from pathlib import Path
import torch
from torch.nn import functional as F
from transport import mix_native, ContextTransport, FLAT_SHA, sha_file, ANGLE
ROOT=Path(__file__).resolve().parents[1]
FLAT=ROOT/'source/main/ziwago/organism/flat.py'
class Tests(unittest.TestCase):
 def test_exact_native_seam(self):
  self.assertEqual(sha_file(FLAT),FLAT_SHA)
  tree=ast.parse(FLAT.read_text())
  f=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='_language_token_components')
  calls=[n for n in ast.walk(f)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='_transmit_temporal_vector']
  self.assertEqual(len(calls),1);self.assertEqual(ast.unparse(calls[0]),'self._transmit_temporal_vector(mesh_state)')
  steps=[n for n in ast.walk(f)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='step'and ast.unparse(n.func.value)=='self.spiking_language_loop']
  self.assertEqual(len(steps),1);self.assertEqual(ast.unparse(steps[0].args[0]),'token_input');self.assertLess(calls[0].lineno,steps[0].lineno)
 def test_actual_temporal_encoding(self):
  from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
  tree=ast.parse(FLAT.read_text());f=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='_transmit_temporal_vector')
  env=dict(torch=torch,F=F);exec(compile(ast.Module(body=[f],type_ignores=[]),str(FLAT),'exec'),env)
  core=types.SimpleNamespace(temporal_mode='normal',temporal_codec=ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1,bins_per_gamma=81))
  native=env[f.name];x=F.normalize(torch.arange(1,65,dtype=torch.float32),dim=0);a=torch.eye(64)[3];b=torch.eye(64)[29]
  y,ok=mix_native(x,a);z,ok2=mix_native(x,b);self.assertTrue(ok and ok2)
  self.assertAlmostEqual(float(y@x),math.cos(ANGLE),places=6);self.assertAlmostEqual(float(y.norm()),float(x.norm()),places=6)
  self.assertFalse(torch.equal(y,z));self.assertFalse(torch.equal(native(core,y),native(core,z)))
  self.assertTrue(torch.equal(mix_native(x,a,'sham')[0],mix_native(x,b,'sham')[0]))
  # Native transport can still quantize contextual differences; these two
  # illustrative directions survive, not a general injectivity guarantee.
 def test_failure_controls(self):
  x=torch.eye(64)[0];self.assertIs(mix_native(x,x)[0],x)
  for bad in (torch.zeros(64),torch.ones(63),torch.ones(64,dtype=torch.float64),torch.full((64,),float('nan'))):
   with self.assertRaises(RuntimeError):mix_native(x,bad)
 def test_actual_component_authority_and_revocation(self):
  from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
  from reader import ReadLease,FIELDS,_bank_digest
  from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
  from ziwago.cognition.language.parts.readout_math import ReadoutMath
  import role_source_panel as rp
  event=rp.source_event('x','train',0,'Liam','Nora','giver')
  reg=Registry();occ=tuple(rp.receipt(event,o,LiteralOccurrence)for o in event.occurrences)
  for r in occ:reg.add(r)
  ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);scope=PilotScope(ro,reg,capacity=8)
  bank=capture_bank(ro);q=torch.eye(64)[0];stage=scope.stage(ro,bank,(),occ[0],q.numpy().copy(),[1,7],[],1.)
  self.assertTrue(scope.validate_stage(ro,bank,(),stage))
  for k in FIELDS:setattr(ro,k,getattr(stage.bank,k).clone())
  before=_bank_digest(ro);ledger=dict(((event.source_id,o),r)for o,r in zip(event.occurrences,occ))
  try:
   with ReadLease(ro,scope,stage.rows)as lease:
    d=lease.cleanup(ro,event.prompt,occ[0],q,ReadoutMath.compute_cortical_sdr2048([1,7],normalize=False));self.assertTrue(d.authority)
    c=types.SimpleNamespace(core=object(),mode='stable_role',event=event,receipt=occ[0],writer=types.SimpleNamespace(registry=reg,receipts=ledger),ro=ro,lease=lease,selected=d)
    t=ContextTransport(c,'off',lambda _:None);t.captures=[(d,occ,torch.eye(64)[1])]
    self.assertIs(t._current()[0][0],d)
    from dataclasses import replace
    c.selected=replace(d);self.assertEqual(t._current(),(None,'no_exact_context_capture'));c.selected=d
    reg.revoke(occ[1].occurrence_id);self.assertEqual(t._current(),(None,'context_authority_revoked'))
    c.selected=None;self.assertEqual(t._current(),(None,'no_selected_source_row'))
   self.assertEqual(_bank_digest(ro),before)
  finally:scope.close()
 def test_off(self):
  import contextlib
  c=types.SimpleNamespace(core=object(),mode='stable_role');log=[]
  @contextlib.contextmanager
  def scope(training=False):log.append(('in',training));yield;log.append(('out',training))
  c.scope=scope;t=ContextTransport(c,'off',log.append)
  with t.scope(training=True):self.assertTrue(t.active)
  self.assertEqual(log,[('in',True),('out',True)]);self.assertFalse(t.active)
if __name__=='__main__':unittest.main()

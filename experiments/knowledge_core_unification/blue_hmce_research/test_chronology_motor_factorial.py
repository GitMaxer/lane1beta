"""Actual pinned native clause selection/preparation on detached fixture only."""
import copy,json,types,unittest
from pathlib import Path
import torch
from chronology_motor_factorial import CELLS,assignment,paired_inventory,native_motor,OrderMotorFactorialScope,plan
from source_qualified_dedup_v2 import G13cV2Scope
from chronology_native_bridge import tensor
from test_source_qualified_dedup import ActualMethodFixture,ledger
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
PACKET=json.loads(Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())
class Fixture(ActualMethodFixture):
 def __init__(self,s,bad=None):super().__init__(s,bad);self.learning_enabled=False;self._evaluation_depth=1

class Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);self.srcs=paired_inventory(PACKET)[0]
 def run_cell(self,source,cell,*,bad=None,edit=None):
  c=Fixture(source,bad);l=ledger(source);log=[];a=assignment(source,cell)
  if edit:edit(c,l)
  with G13cV2Scope(c,source,l,log.append,a['dedup_mode']).scope()as ch:
   with OrderMotorFactorialScope(c,source,ch,cell,log.append,read_only=True).scope()as m:p,dec=c.run()
   q=m.qualified
  self.assertNotIn('_prepare_language_sequence',vars(c));return p,dec,c.steps,log,q
 def test_all_four_actual_native_cells(self):
  for s in self.srcs:
   runs={k:self.run_cell(s,k)for k in CELLS}
   for k,(p,d,steps,logs,ok)in runs.items():
    a=assignment(s,k);f,orig,forward,mot,geo=plan(p,a);self.assertTrue(ok);self.assertEqual(len(steps),3);self.assertEqual([tensor(x)for x in steps],[tensor(x)for x in f+[forward]]);r=next(x for x in logs if x['stage']=='G13H_factorial_receipt');prop=[x['actual_input']for x in logs if x['stage']=='chronology_actual_prep_step'];self.assertEqual(prop,[tensor(x)for x in f+[orig]]);self.assertEqual(r['native_proposed_motor'],tensor(orig));self.assertEqual(r['actual_forwarded_motor'],tensor(forward));self.assertEqual(r['geometry'],geo);self.assertEqual(r['writer'],False);self.assertEqual(r['decoder_sum_modified'],False);self.assertEqual(tensor(d),tensor(runs['AB_A'][1]))
   x,y,z,t=[runs[k][2]for k in CELLS];self.assertTrue(torch.equal(x[2],z[2])and torch.equal(y[2],t[2]));self.assertTrue(torch.equal(x[0],y[0])and torch.equal(x[1],y[1])and torch.equal(z[0],t[0])and torch.equal(z[1],t[1]));self.assertTrue(torch.equal(x[0],z[1])and torch.equal(x[1],z[0]));self.assertFalse(torch.equal(x[2],y[2]))
 def test_no_foreign_untyped_or_ambiguous_authority(self):
  s=self.srcs[0]
  for bad,edit in [('missing_label',None),('same_row',None),(None,lambda c,l:l.rows[0].add('foreign')),(None,lambda c,l:l.rows.__setitem__(2,set(l.rows[1])))]:
   p,dec,st,logs,ok=self.run_cell(s,'AB_A',bad=bad,edit=edit);self.assertFalse(ok);self.assertTrue(any(x['stage']=='G13H_factorial_refused'for x in logs));self.assertFalse(any(x['stage']=='G13H_actual_forwarded_step'for x in logs))
 def test_literal_assignment_and_mode_tamper(self):
  a,b=self.srcs;self.assertEqual(assignment(a,'AB_A')['stable_event_key_shas'],assignment(b,'AB_A')['stable_event_key_shas']);self.assertEqual(assignment(a,'AB_A')['physical_order'],assignment(b,'AB_A')['physical_order'][::-1]);bad=copy.deepcopy(a);bad['events'][0]['participants']['sender']['ref']['sites'][0]+=1
  with self.assertRaises((RuntimeError,ValueError)):assignment(bad,'AB_A')
  bad=copy.deepcopy(a);bad['query']['marker']['literal']='last'
  with self.assertRaises((RuntimeError,ValueError)):assignment(bad,'AB_A')
  core=Fixture(a);l=ledger(a);logs=[];ass=assignment(a,'AB_A');wrong='source_qualified'if ass['dedup_mode']=='order_sham'else'order_sham'
  with G13cV2Scope(core,a,l,logs.append,wrong).scope()as ch:
   with self.assertRaises((RuntimeError,ValueError)):OrderMotorFactorialScope(core,a,ch,'AB_A',logs.append,read_only=True)
 def test_no_training_permission(self):
  s=self.srcs[0];c=Fixture(s);l=ledger(s);a=assignment(s,'AB_A');logs=[]
  with G13cV2Scope(c,s,l,logs.append,a['dedup_mode']).scope()as ch:
   with self.assertRaises((RuntimeError,ValueError)):OrderMotorFactorialScope(c,s,ch,'AB_A',logs.append)
   c.learning_enabled=True
   with self.assertRaises((RuntimeError,ValueError)):OrderMotorFactorialScope(c,s,ch,'AB_A',logs.append,read_only=True)
 def test_bad_native_physical_boundary_refuses_before_substitution(self):
  s=self.srcs[0];c=Fixture(s);l=ledger(s);a=assignment(s,'AB_A');log=[]
  # Simulated prior native prep fault changes actual proposed third shape.
  # This is deliberately altered fixture, not an observed live native failure.
  old=Flat._prepare_language_sequence
  def faulty(q,pp=None,*aa,**kw):
   # Use actual native selected objects and real initial two physical calls,
   # but inject malformed third proposal before the factorial can forward it.
   c._single_tick_cortical_step(pp[0]);c._single_tick_cortical_step(pp[1]);c._single_tick_cortical_step(native_motor(pp[-1]).reshape(1,64));return None
  c._prepare_language_sequence=faulty
  with G13cV2Scope(c,s,l,log.append,a['dedup_mode']).scope()as ch:
   with OrderMotorFactorialScope(c,s,ch,'AB_A',log.append,read_only=True).scope()as m:
    with self.assertRaises((RuntimeError,ValueError)):c.run()
    self.assertFalse(m.qualified)
  self.assertEqual(len(c.steps),2);self.assertEqual(sum(r['stage']=='G13H_actual_forwarded_step'for r in log),2)
if __name__=='__main__':unittest.main()

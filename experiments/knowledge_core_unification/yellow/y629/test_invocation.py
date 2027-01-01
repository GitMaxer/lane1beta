"""Regression: archive path never shadowed by historical protected tuple."""
import ast,unittest,inspect
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y629 import run
class Invocation(unittest.TestCase):
 def test_archive_path_binding(self):
  sig=inspect.signature(run.run);self.assertIn('prior_path',sig.parameters);source=ast.parse(inspect.getsource(run.run));loads=[];stores=[]
  for n in ast.walk(source):
   if isinstance(n,ast.Name) and n.id=='prior_path':(stores if isinstance(n.ctx,ast.Store) else loads).append(n)
  self.assertEqual(stores,[]);self.assertEqual(len(loads),1);call=next(n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='study');self.assertEqual(call.args[-1].id,'prior_path');self.assertNotEqual(call.args[-1].id,'prior')
if __name__=='__main__':unittest.main()

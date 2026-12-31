import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.typed_space_bank import TypedSpaceBank,TypedTrace
from experiments.knowledge_core_unification.hmce.discovery import Trace

class TypedBankTests(unittest.TestCase):
 def test_no_unknown_default(self):
  g=TypedSpaceBank((),());p=g.predict('unknown',np.eye(64)[0]);self.assertEqual(p.status,'unqualified_type');self.assertIsNone(p.vector);self.assertFalse(p.execution_permitted)
 def test_duplicate_group_relabel_does_not_create_new_evidence(self):
  x=Trace('same',(np.eye(64)[0],np.eye(64)[1]));a=TypedTrace('a',x);b=TypedTrace('b',x)
  with self.assertRaises(ValueError):TypedSpaceBank((a,),(b,))
 def test_type_cap_and_invalid_type(self):
  with self.assertRaises(ValueError):TypedTrace('',Trace('x',(np.eye(64)[0],)))
  x=TypedTrace('a',Trace('x',(np.eye(64)[0],)));y=TypedTrace('b',Trace('y',(np.eye(64)[1],)))
  with self.assertRaises(ValueError):TypedSpaceBank((x,),(y,),max_types=1)

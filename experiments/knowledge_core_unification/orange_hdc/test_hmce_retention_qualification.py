import unittest
from hmce_retention_qualification import CurrentHMCEGroups
class Qualify(unittest.TestCase):
 def test_exact_groups_alias_homonym_and_revocation(self):
  x=CurrentHMCEGroups('test-retention',('a','b','c'))
  try:
   o=x.observe('s0',0,'a',b'entity[x] name[Alice] giver');self.assertIsNone(x.qualify(o));p=x.observe('s1',0,'b',b'entity[x] name[Alicia] receiver');r=x.qualify(p);self.assertIsNotNone(r);self.assertEqual(x.qualify(o).group_id,r.group_id);self.assertTrue(x.current(r));self.assertFalse(r.execution_permitted)
   u=x.observe('s2',0,'a',b'entity[y] name[Alice] giver');v=x.observe('s3',0,'b',b'entity[y] name[Alice] giver');self.assertNotEqual(x.qualify(v).group_id,r.group_id);self.assertIsNone(x.observe('evil',0,'x',b'entity[z] name[Alice] giver'));self.assertIsNone(x.observe('denied',0,'a',b'denial: entity[x] name[Alice] giver'));x.revoke(o);self.assertFalse(x.current(r));self.assertIsNone(x.qualify(p));q=x.observe('s4',0,'c',b'entity[x] name[Alex] observed');self.assertIsNotNone(x.qualify(q));self.assertFalse(x.current(r));self.assertEqual(x.qualify(q).group_id,r.group_id)
  finally:x.close()
 def test_foreign_revision(self):
  x=CurrentHMCEGroups('a',('a','b'));y=CurrentHMCEGroups('b',('a','b'))
  try:
   a=x.observe('s',0,'a',b'entity[x] name[A] giver');b=x.observe('t',0,'b',b'entity[x] name[A] giver');r=x.qualify(a);self.assertFalse(y.current(r));x.observe('s',1,'a',b'entity[y] name[A] giver',0);self.assertFalse(x.current(r));self.assertIsNone(x.qualify(b))
  finally:x.close();y.close()

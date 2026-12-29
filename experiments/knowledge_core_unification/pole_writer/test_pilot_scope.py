import unittest
import numpy as np
from writer import Bank
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
class Owner:pass
def receipt(i,text,role='entity',revision=0):
 raw=('what about '+text).encode();return LiteralOccurrence('s',str(i),revision,str(i)+':'+str(revision)+':'+role,raw,len(b'what about '),len(raw),role,'animal',text)
class Tests(unittest.TestCase):
 def test_staged_source_only_selection(self):
  o=Owner();reg=Registry();a,b,p=receipt(1,'fox'),receipt(2,'owl'),receipt(3,'fox');[reg.add(r)for r in(a,b,p)];s=PilotScope(o,reg,2);bank=Bank();q=np.eye(64,dtype=np.float32)[0];x=s.stage(o,bank,(),a,q,[1],[99],1.);y=s.stage(o,x.bank,x.rows,b,q,[2],[99],1.);self.assertEqual((x.row,y.row),(0,1));self.assertTrue(s.validate_stage(o,x.bank,x.rows,y));self.assertEqual(capture_bank(y.bank).digest(),y.bank.digest());self.assertEqual(s.eligible_rows(o,y.rows,p),(0,));self.assertEqual(s.choose(o,y.rows,p,q),('MERGE',0));z=s.stage(o,y.bank,y.rows,p,q,[1],[1234],1.);self.assertEqual(z.row,0);self.assertFalse(z.execution_permitted);self.assertEqual(len(bank.w_ca3_attractors),0);self.assertIs(y.rows,z.rows);self.assertEqual(s.eligible_rows(o,z.rows,b),(1,))
  reg.revoke(a.occurrence_id);
  with self.assertRaises(ValueError):s.validate_stage(o,y.bank,y.rows,z)
  self.assertEqual(s.eligible_rows(o,z.rows,p),());self.assertIsNone(s.stage(o,z.bank,z.rows,p,q,[1],[99],1.))
 def test_captured_original_no_hook_recursion(self):
  from unittest.mock import patch
  from writer import ReadoutBanks
  from pilot_scope import _NATIVE_IMPRINT
  self.assertIs(_NATIVE_IMPRINT,ReadoutBanks._imprint_ca3_pole);o=Owner();reg=Registry();a=receipt(1,'fox');reg.add(a);s=PilotScope(o,reg);q=np.eye(64,dtype=np.float32)[0]
  with patch.object(ReadoutBanks,'_imprint_ca3_pole',side_effect=AssertionError('unexpected wrapped call'))as trap:
   x=s.stage(o,Bank(),(),a,q,[1],[2],1.);self.assertEqual(x.row,0);trap.assert_not_called()
 def test_scope_and_conflict(self):
  o=Owner();reg=Registry();a=receipt(1,'fox');reg.add(a);s=PilotScope(o,reg);q=np.eye(64,dtype=np.float32)[0]
  with self.assertRaises(ValueError):s.choose(Owner(),(),a,q)
  reg.add(receipt(1,'fox',role='patient'));self.assertFalse(reg.current(a));self.assertEqual(s.choose(o,(),a,q),('REFUSE',None));s.close()
  with self.assertRaises(ValueError):s.choose(o,(),a,q)
 def test_literal_and_revision(self):
  from dataclasses import replace
  reg=Registry();a=receipt(1,'fox');reg.add(a)
  with self.assertRaises(ValueError):replace(a,identity='owl')
  b=receipt(1,'fox',revision=1);reg.add(b);self.assertFalse(reg.current(a));self.assertTrue(reg.current(b))
if __name__=='__main__':unittest.main()

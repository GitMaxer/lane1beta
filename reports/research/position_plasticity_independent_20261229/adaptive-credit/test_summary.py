import unittest,copy,json
from pathlib import Path
from summary import summary,proposal
class AuditTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.d=json.loads((Path(__file__).parent/'302_adaptive.json').read_text())
 def test_native_receipt(self):self.assertEqual(summary(self.d)['event_count'],84)
 def test_tamper_schedule(self):
  d=copy.deepcopy(self.d);d['schedule'][1]['shares']['11376']+=.01
  with self.assertRaises(AssertionError):summary(d)
 def test_tamper_feedback(self):
  d=copy.deepcopy(self.d);d['feedback'][0]['feedback']['11376']['margins'][0]+=.01
  with self.assertRaises(AssertionError):summary(d)
 def test_tamper_event_owner_read(self):
  d=copy.deepcopy(self.d);next(z for z in d['events'] if z['used'])['read_sha']='bad'
  with self.assertRaises(AssertionError):summary(d)
 def test_shift_control_shape(self):
  d=copy.deepcopy(self.d);d['events'][1]['key']=d['events'][0]['key']
  with self.assertRaises(AssertionError):summary(d)
if __name__=='__main__':unittest.main()

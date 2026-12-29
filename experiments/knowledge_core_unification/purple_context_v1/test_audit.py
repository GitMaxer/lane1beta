import unittest, copy, json, os
from pathlib import Path
from audit import fp32_digest, diff, cos, verify
class Test(unittest.TestCase):
 def test_digest(self):
  a=dict(v=[0.,-0.,1.],shape=[3]);b=dict(v=[0.,0.,1.],shape=[3]);self.assertNotEqual(fp32_digest(a),fp32_digest(b))
 def test_shape(self):
  a=dict(v=[0.,1.],shape=[2]);b=dict(v=[0.,1.],shape=[1,2]);self.assertNotEqual(fp32_digest(a),fp32_digest(b))
 def test_distance(self):
  a=dict(v=[1.,0.]);b=dict(v=[0.,1.]);self.assertAlmostEqual(diff(a,b),2**.5);self.assertEqual(cos(a,b),0.)
 def test_nonfinite(self):
  with self.assertRaises(AssertionError):fp32_digest(dict(v=[float('nan')],shape=[1]))
class TestNativeReceipts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((Path(os.environ.get('PURPLE_RAW_DIR',str(Path(__file__).parent/'raw')))/'4011.json').read_text())
 def test_full(self):
  r=verify(self.rows);self.assertEqual(r['raw_counts']['typed_vectors'],140);self.assertEqual(r['raw_counts']['ticks'],180)
 def test_tamper(self):
  d=copy.deepcopy(self.rows);d['panel'][0]['read']['read']['v'][0]+=0.125
  with self.assertRaises(AssertionError):verify(d)
 def test_polarity_scope(self):
  d=copy.deepcopy(self.rows);d['negatives'][1]['capture']['authorized']=True
  with self.assertRaises(AssertionError):verify(d)
 def test_row_identity(self):
  d=copy.deepcopy(self.rows);d['panel'][1]['selected_row']=99
  with self.assertRaises(AssertionError):verify(d)
if __name__=='__main__':unittest.main()

import unittest
from order import schedule
class TestOrder(unittest.TestCase):
 def test_factorial(self):
  old=[s for i in reversed(range(6))for s in (f"train-0-{i}",f"train-1-{i}")]
  new=[s if s!="train-1-3"else"train-1-8"for s in old]
  self.assertEqual(schedule(old,new,"historical_sorted"),[s for i in range(6)for s in (f"train-0-{i}",f"train-1-{i}")])
  self.assertEqual(schedule(old,new,"optimal_replaced"),new)
  self.assertEqual(schedule(old,new,"historical_reverse"),old)
  with self.assertRaises(ValueError):schedule(old,old,"optimal_replaced")
  self.assertEqual(schedule(old,old,"historical_sorted"),[s for i in range(6)for s in (f"train-0-{i}",f"train-1-{i}")])
if __name__=="__main__":unittest.main()

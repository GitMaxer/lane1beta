import unittest
from audit import classify
class T(unittest.TestCase):
 def test_no_missing_as_equal(self):self.assertEqual(classify(True,{'raw':'different'}),'UNKNOWN_EARLIEST_BOUNDARY')
 def test_separation_and_collision(self):
  self.assertEqual(classify(True,{'raw':'different','prepared':'equal'}),'PREPARATION_ALIAS');self.assertEqual(classify(True,{'prepared':'different','selected':'equal'}),'POLE_SELECTION_ALIAS');self.assertEqual(classify(True,{'selected':'different','read':'equal'}),'PHYSICAL_READ_ALIAS');self.assertEqual(classify(True,{'read':'different','scores':'equal'}),'DECODER_SCORE_ALIAS');self.assertEqual(classify(True,{'scores':'different'}),'DISTINCT_SCORES_NOT_LEARNING_PROOF');self.assertEqual(classify(False,{'raw':'equal'}),'SAME_SOURCE_NOT_COLLISION')
if __name__=='__main__':unittest.main()

import unittest
from chart_admission import run
class TestAdmission(unittest.TestCase):
    def test_independent_calibration_bounds(self):
        for mode in ('additive','overlap','nonlinear'):
            result=run(2381,mode)
            for row in result['policies'].values():
                self.assertLessEqual(row['cal_unknown_accept'],.01)
                self.assertAlmostEqual(row['test_correct_accepted']+row['test_wrong_accepted'],row['test_known_accept'])
    def test_positive_and_negative_controls(self):
        a=run(2381,'additive')['policies']['chart']
        b=run(2381,'nonlinear')['policies']['chart']
        self.assertGreater(a['test_correct_accepted'],.8)
        self.assertLess(b['test_correct_accepted'],.5)
if __name__=='__main__':unittest.main()

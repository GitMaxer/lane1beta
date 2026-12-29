import unittest
from check_yellow_numeric import compare
class TestComparator(unittest.TestCase):
    def test_allowed_derived_float_only(self):
        self.assertEqual(len(compare({'angle_range':[.125+1e-15,.125]},{'angle_range':[.125,.125]})),1)
        with self.assertRaises(AssertionError):compare({'angle_range':[.125+1e-10]},{'angle_range':[.125]})
    def test_no_digest_status_count_tolerance(self):
        for a,b in [({'count':1},{'count':2}),({'winner':10},{'winner':11}),({'sha':'a'},{'sha':'b'}),({'unapproved':1.0},{'unapproved':1.0+1e-15}),({'angle_range':[1]},{'angle_range':[1.0]})]:
            with self.assertRaises(AssertionError):compare(a,b)
if __name__=='__main__':unittest.main()

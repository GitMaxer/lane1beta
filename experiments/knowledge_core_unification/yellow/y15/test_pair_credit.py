import unittest
from pair_credit import source_parts
class Tests(unittest.TestCase):
    def test_same_cue_role_different_context(self):
        a,b=source_parts('train-0-1-giver-0'),source_parts('train-1-1-giver-1')
        self.assertNotEqual(a[0],b[0]);self.assertEqual(a[1],b[1])
        self.assertNotEqual(a[1],source_parts('train-1-1-receiver-1')[1])
    def test_nontraining_invalid_refused(self):
        for x in ('held-0-1-giver','train-2-1-giver-0','train-0-4-giver-0','train-0-0-partner-0'):
            with self.assertRaises(RuntimeError):source_parts(x)
if __name__=='__main__':unittest.main()

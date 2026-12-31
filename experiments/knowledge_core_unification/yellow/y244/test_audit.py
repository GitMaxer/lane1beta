import unittest
from .audit import audit,pair_bounds
class AuditTests(unittest.TestCase):
    def test_exact_published_counts(self):
        r=audit();self.assertEqual(r['total'],2120);self.assertEqual(r['owner_count'],8)
        self.assertEqual(r['replication']['mesh']['totals_bound'],[9,3,0]);self.assertEqual(r['replication']['mesh']['totals_sham'],[9,3,0])
        self.assertEqual(r['replication']['mesh']['pair_bounds']['possible_discordant_pairs'],[[2,2],[3,3]])
        self.assertEqual(r['replication']['mesh']['pair_bounds']['p_exact_range'],[1.,1.])
if __name__=='__main__':unittest.main()

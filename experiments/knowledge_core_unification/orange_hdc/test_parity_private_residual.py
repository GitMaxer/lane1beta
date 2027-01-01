import unittest,torch
from benchmark_parity_private_residual import case,col_archive
from native_flat_scope import t_sha
class PrivateParity(unittest.TestCase):
 def test_absolute_columns_exact_and_no_rounding(self):
    a=torch.randn(8,9,generator=torch.Generator().manual_seed(9),dtype=torch.float64);b=a.clone();b[4:,2]+=0.31;ids,v=col_archive(a,b,4);self.assertEqual(ids.tolist(),[2]);c=a.clone();c[4:,ids]=v;self.assertEqual(t_sha(c),t_sha(b))
 def test_tiny_private_and_shared_reconstruction(self):
    M=torch.randn(64,256,generator=torch.Generator().manual_seed(19),dtype=torch.float64);r=case(M,8,.95,22611,64)['detail'];self.assertTrue(r['private_split_exact']);self.assertLessEqual(r['even_private_bytes'],r['full_private_bytes'])
    for e in r['evaluations']:
        z=e['modes'];self.assertEqual(z['private_full']['B_scores_sha'],z['private_even_split']['B_scores_sha']);self.assertTrue(z['private_even_split']['A_exact'])

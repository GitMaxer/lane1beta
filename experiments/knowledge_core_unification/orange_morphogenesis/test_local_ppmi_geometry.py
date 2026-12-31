import unittest
import numpy as np
from scipy import sparse
from .benchmark_corpus_ppmi_geometry import prior,local_ppmi
class TestLocalPPMI(unittest.TestCase):
    def test_exact_row_local_withdrawal(self):
        a=sparse.csr_matrix(np.array([[3,2,0],[0,2,1],[1,0,1]],dtype=np.int32));b=sparse.csr_matrix(np.array([[2,0,0],[0,0,0],[0,0,0]],dtype=np.int32))
        p=prior(a);x=local_ppmi(a+b,p);y=local_ppmi(a,p);z=local_ppmi((a+b-b)[:1],p)
        self.assertEqual((x[1:]!=y[1:]).nnz,0);self.assertEqual((z!=y[:1]).nnz,0)
        self.assertEqual(local_ppmi(sparse.csr_matrix((1,3)),p).nnz,0)

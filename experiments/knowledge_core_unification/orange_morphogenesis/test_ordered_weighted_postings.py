import numpy as np
import pytest
from ziwago.core import harmonic_microzones as h
from .harmonic_sparse_postings import HarmonicSparsePostings
from .ordered_weighted_postings import count_field,scores,topk,verify

def test_exact_weighted_source_query_and_order_pin():
    b=np.arange(400).reshape(10,8,5)%256;t=h.NativeMicrozoneTable(tuple(range(10)),h._canonical_bins(b),h.encode(b));index=HarmonicSparsePostings(t,source_generation='a'*64);p=index.pin();frame=b[:3];z,q=count_field(frame,1);s=scores(index,frame,1,expected_index=p,expected_source='a'*64);truth=sum(q[m,b[:,m,:]].sum(-1)for m in range(8));np.testing.assert_array_equal(s,truth);r=topk(index,frame,1,3,expected_index=p,expected_source='a'*64);assert verify(r,index,frame,expected_index=p,expected_source='a'*64);assert not verify(r,index,frame[::-1],expected_index=p,expected_source='a'*64);assert not verify(r,index,frame,expected_index=p,expected_source='b'*64)

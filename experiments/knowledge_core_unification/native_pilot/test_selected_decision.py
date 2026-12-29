"""Identity rather than equal tensor bytes must bind a transient native receipt."""
import unittest
from types import SimpleNamespace
import torch
from scoped_query import selected_decision

def dec(v,r):
    return SimpleNamespace(vector=v,receipt=SimpleNamespace(row=r)if r is not None else None)

class Tests(unittest.TestCase):
    def test_equal_fallback_cannot_borrow_issued_receipt(self):
        a=torch.arange(64,dtype=torch.float32)
        fallback=a.clone()
        self.assertTrue(torch.equal(a,fallback))
        self.assertIsNone(selected_decision(fallback,[dec(a,0),dec(fallback,None)]))
    def test_equal_distinct_issued_rows(self):
        a=torch.arange(64,dtype=torch.float32);b=a.clone()
        d0,d1=dec(a,0),dec(b,1)
        self.assertIs(selected_decision(a,[d0,d1]),d0)
        self.assertIs(selected_decision(b,[d0,d1]),d1)
    def test_copy_and_duplicate_abstain(self):
        a=torch.arange(64,dtype=torch.float32);issued=dec(a,0)
        self.assertIsNone(selected_decision(a.clone(),[issued]))
        self.assertIsNone(selected_decision(a,[issued,dec(a,1)]))
    def test_unissued_no_authority_even_if_unique(self):
        a=torch.arange(64,dtype=torch.float32)
        self.assertIsNone(selected_decision(a,[dec(a,None)]))

if __name__=='__main__':unittest.main()

import unittest,numpy as np
from .context_bank import ContextBank
class Test(unittest.TestCase):
 def test_no_context_mix_and_atomic_revoke(self):
    b=ContextBank('o',('A','D','E'))
    for i,ctx in enumerate(('A','D','E')):
        for j,s in enumerate(('x','y')):b.put(ctx,s,0,np.full((1,8,2),i*10+j+1),owner='o',generation=b.generation)
    old=b.generation
    for i,ctx in enumerate(('A','D','E')):np.testing.assert_array_equal(b.exclude(ctx,'x',owner='o',generation=old)[0],np.full((8,2),i*10+2))
    with self.assertRaises(ValueError):b.revoke_source('x',{'A':0},owner='o',generation=old)
    self.assertEqual(b.generation,old);b.exclude('D','x',owner='o',generation=old)
    b.revoke_source('x',{'A':0,'D':0,'E':0},owner='o',generation=old)
    with self.assertRaises(ValueError):b.exclude('A','x',owner='o',generation=b.generation)
    with self.assertRaises(ValueError):b.exclude('D','y',owner='o',generation=old)
    with self.assertRaises(ValueError):b.put('E','x',0,np.ones((1,8,2),dtype=int),owner='o',generation=b.generation)
if __name__=='__main__':unittest.main()

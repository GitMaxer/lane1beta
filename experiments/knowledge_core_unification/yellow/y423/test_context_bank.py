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
 def test_typed_revocation_and_no_partial_change(self):
    b=ContextBank('o',('A',));b.put('A','s',0,np.ones((1,8,2),dtype=int),owner='o',generation=0)
    for revisions,generation in (({'A':False},1),({'A':0},True),({'A':0.0},1)):
        with self.assertRaises(ValueError):b.revoke_source('s',revisions,owner='o',generation=generation)
    self.assertEqual(b.generation,1);self.assertIn('s',b._banks['A']._groups)
    with self.assertRaises(ValueError):b._banks['A'].revoke('s',False,owner=b._banks['A'].owner,generation=1)
    self.assertEqual(b.revoke_source('s',{'A':0},owner='o',generation=1),2)
if __name__=='__main__':unittest.main()

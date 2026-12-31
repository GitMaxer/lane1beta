import dataclasses
import unittest,itertools
from .learned_lexicon import learn,resolve
class TestLexicon(unittest.TestCase):
 def setUp(self):
  self.enc=lambda t:list(map(ord,t.strip()));self.dec=lambda ids:''.join(map(chr,ids));self.pin='a'*64
  self.V=('amber','ivory','indigo');self.C=('north','south','east')
  # Shared literals in two roles. No role-marker names given to learn().
  self.rows=tuple((f'{i}-{j}-{k}',f'actor {self.V[i]} receives patient {self.V[j]} under room {self.C[k]}.',(i,j,k))for i,j,k in itertools.product(range(3),repeat=3))
  self.lex=learn(self.rows,self.enc,self.dec,self.pin)
 def test_induce_roles_and_same_literal_polysemy(self):
  self.assertEqual({(b.marker,b.axis)for b in self.lex.bindings},{('actor',0),('patient',1),('room',2)})
  for i,j,k in itertools.product(range(3),repeat=3):
   status,v,s=resolve(self.lex,f'room {self.C[k]}, patient {self.V[j]} with actor {self.V[i]}',self.enc,self.dec,self.pin)
   self.assertEqual((status,v),('observed_source_cue',(i,j,k)));self.assertEqual(len(s),3)
 def test_ambiguous_stale_unknown(self):
  for t in ('actor amber patient ivory room north actor ivory','actor amber patient ivory room west','actor amber patient ivory','actor north patient amber room east'):
   self.assertNotEqual(resolve(self.lex,t,self.enc,self.dec,self.pin)[0],'observed_source_cue')
  self.assertEqual(resolve(self.lex,'actor amber patient ivory room north',self.enc,self.dec,'b'*64)[0],'stale_source')
 def test_confounded_source_refuses(self):
  rows=tuple((s,t,(v[0],v[0],v[0]))for s,t,v in self.rows)
  self.assertRaises(ValueError,learn,rows,self.enc,self.dec,self.pin)
 def test_unissued_and_mutated_binding_refused(self):
  original=self.lex
  # Same pin, same type, and recomputed digest cannot grant source authority.
  other=dataclasses.replace(original,bindings=tuple(reversed(original.bindings)))
  self.assertEqual(resolve(other,'actor amber patient ivory room north',self.enc,self.dec,self.pin)[0],'stale_source')
  object.__setattr__(original,'bindings',tuple(reversed(original.bindings)))
  self.assertEqual(resolve(original,'actor amber patient ivory room north',self.enc,self.dec,self.pin)[0],'stale_source')
if __name__=='__main__':unittest.main()

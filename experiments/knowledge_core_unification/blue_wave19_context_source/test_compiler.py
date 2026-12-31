import dataclasses
import unittest
from .compiler import learn,resolve
class TestContextCompiler(unittest.TestCase):
 def setUp(self):
  self.enc=lambda t:list(map(ord,t.strip()));self.dec=lambda ids:''.join(map(chr,ids));self.pin='a'*64
  self.A=('amber','ivory','indigo');self.B=('circle','triangle','square');self.C=('north','south','east')
  obs=tuple((f'{i}-{j}-{k}',f'Module {a} carries marker {b} in chamber {c}.',(i,j,k))for i,a in enumerate(self.A)for j,b in enumerate(self.B)for k,c in enumerate(self.C)if i!=j)
  self.c=learn(obs,self.enc,self.dec,self.pin)
 def test_polysemy_independent_identity(self):
  for i,a in enumerate(self.A):
   for j,b in enumerate(self.B):
    for k,c in enumerate(self.C):
     s,v,sp=resolve(self.c,f'In chamber {c}, marker {b} belongs to module {a}.',self.enc,self.dec,self.pin)
     self.assertEqual((s,v),('observed_source_cue',(i,j,k)));self.assertEqual(len(sp),3)
 def test_refusal(self):
  for x in ('module amber marker circle','chamber north chamber south module amber marker circle','chamber west module amber marker circle','chamber north module circle marker amber'):
   self.assertNotEqual(resolve(self.c,x,self.enc,self.dec,self.pin)[0],'observed_source_cue')
  self.assertEqual(resolve(self.c,'chamber north module amber marker circle',self.enc,self.dec,'b'*64)[0],'stale_source')
 def test_unissued_and_mutated_binding_refused(self):
  original=self.c
  # Same pin, same type, and recomputed digest cannot grant source authority.
  other=dataclasses.replace(original,bindings=tuple(reversed(original.bindings)))
  self.assertEqual(resolve(other,'chamber north module amber marker circle',self.enc,self.dec,self.pin)[0],'stale_source')
  object.__setattr__(original,'bindings',tuple(reversed(original.bindings)))
  self.assertEqual(resolve(original,'chamber north module amber marker circle',self.enc,self.dec,self.pin)[0],'stale_source')
if __name__=='__main__':unittest.main()

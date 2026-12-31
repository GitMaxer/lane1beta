import dataclasses
import unittest
from .source_compiler import learn,resolve
class TestCompiler(unittest.TestCase):
 def setUp(self):
  self.pin='c'*64;self.enc=lambda x:list(map(ord,x.strip()));self.dec=lambda ids:''.join(map(chr,ids))
  self.A=('amber','ivory','indigo');self.B=('circle','triangle','square')
  self.c=learn(tuple((str(i)+str(j),f'Module {a} carries marker {b}.',(i,j))for i,a in enumerate(self.A)for j,b in enumerate(self.B)if i!=j),self.enc,self.dec,self.pin)
 def test_unknown_new_form(self):
  for i,a in enumerate(self.A):
   for j,b in enumerate(self.B):
    s,v,sp=resolve(self.c,f'The marker {b} lies beside module {a}.',self.enc,self.dec,self.pin)
    self.assertEqual((s,v),('observed_source_cue',(i,j)));self.assertEqual(len(sp),2)
 def test_fail_closed(self):
  for x in ('module amber marker circle module ivory','module amber marker circle marker triangle','module amber','module circle marker amber','module cobalt marker circle'):
   self.assertNotEqual(resolve(self.c,x,self.enc,self.dec,self.pin)[0],'observed_source_cue')
  self.assertEqual(resolve(self.c,'module amber marker circle',self.enc,self.dec,'d'*64)[0],'stale_source')
 def test_conflict_no_source(self):
  self.assertRaises(ValueError,learn,(('a','module amber marker circle',(0,0)),('b','module amber marker triangle',(1,1))),self.enc,self.dec,self.pin)
 def test_unissued_and_mutated_binding_refused(self):
  original=self.c
  # Same pin, same type, and recomputed digest cannot grant source authority.
  other=dataclasses.replace(original,bindings=tuple(reversed(original.bindings)))
  self.assertEqual(resolve(other,'module amber marker circle',self.enc,self.dec,self.pin)[0],'stale_source')
  object.__setattr__(original,'bindings',tuple(reversed(original.bindings)))
  self.assertEqual(resolve(original,'module amber marker circle',self.enc,self.dec,self.pin)[0],'stale_source')
if __name__=='__main__':unittest.main()

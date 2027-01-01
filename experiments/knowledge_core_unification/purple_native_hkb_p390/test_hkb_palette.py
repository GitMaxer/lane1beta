"""Detached HKB palette geometry and fixed cue/sham engineering tests."""
import unittest
import torch
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from .hkb_native import cue

class PaletteTests(unittest.TestCase):
 def test_lifecycle_and_exact_flat(self):
  for width in (256,512):
   with self.subTest(width=width):
    m=PaletteMemory.initial(width);frozen=PaletteMemory.initial(width)
    initial=m.interface.gate.issued.memory.generation
    self.assertTrue(all(m.read(s,c)['value']is None for s,c,_,_ in ACQUIRE))
    self.assertEqual(m.writes(ACQUIRE).status,'source_and_memory_current')
    self.assertNotEqual(initial,m.interface.gate.issued.memory.generation)
    expected=('high','low','low','high')
    for (s,c,_,_),v in zip(ACQUIRE,expected):
      h=m.read(s,c);self.assertEqual(h['value'],v);self.assertEqual(h['identity'],'sensor');self.assertEqual(m.read(s,c,flat=True)['value'],v);self.assertIsNone(frozen.read(s,c)['value'])
    m.writes(REVISE);m.revoke_one('jade','visible');self.assertEqual(tuple(m.read(s,c)['value'] for s,c,_,_ in ACQUIRE),('low',None,'low','high'))
    m.conflict('onyx','visible',8);self.assertIsNone(m.read('onyx','visible')['value']);self.assertEqual(m.read('quartz','visible')['value'],'high');self.assertEqual(m.read('obsidian','visible')['value'],'low')
 def test_unknown_uncertain_wrong_context(self):
  m=PaletteMemory.initial(256);m.writes(ACQUIRE)
  for flat in (False,True):
   self.assertIsNone(m.read('amber','ultraviolet',flat=flat)['value']);self.assertIsNone(m.read('amber','visible',flat=flat,uncertain=True)['value'])
 def test_norm_angle_chord_sham(self):
  r=torch.Generator().manual_seed(7); a=torch.randn(64,generator=r);b=torch.randn(64,generator=r);u,x=cue(a,b,False,torch);v,y=cue(a,b,True,torch)
  for k in ('angle_cos','output_norm','chord'):self.assertAlmostEqual(x[k],y[k],places=5)
  self.assertFalse(torch.equal(u,v));self.assertEqual(x['base_sha'],y['base_sha'])
if __name__=='__main__':unittest.main()

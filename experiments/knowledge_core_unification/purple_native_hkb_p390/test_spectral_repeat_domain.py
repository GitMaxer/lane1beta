"""Actual detached HKB geometry for the second independent authored corpus."""
import unittest,hashlib
from . import spectral_memory as spectral
class TestRepeatDomain(unittest.TestCase):
 def test_new_independent_domain(self):
  old=(spectral.TARGETS,spectral.CONTEXTS)
  try:
   from . import spectral_repeat_native as r
   r.configure()
   self.assertTrue(set(old[0]).isdisjoint(r.TARGET_IDENTITIES));self.assertTrue(set(old[1]).isdisjoint(r.TARGET_CONTEXTS))
   d=spectral.dataset(r.TARGET_SEED,2);self.assertEqual(len(d['values']),36)
   for w in (256,512):
    m=spectral.SpectralMemory.initial(w,2);t=spectral.fit(m,spectral.fixtures(2),lambda p:tuple((1. if x%2 else -1.)/8 for x in hashlib.sha512(p.encode()).digest()))
    for i in range(0,len(d['acquire']),16):self.assertEqual(m.writes(d['acquire'][i:i+16]).status,'source_and_memory_current')
    for s,c in sorted(d['values']):
     a=spectral.read(m,t,t.fingerprint,s,c);b=spectral.read(m,t,t.fingerprint,s,c,flat=True)
     self.assertEqual(a['vector'],b['vector']);self.assertEqual(a['profile'],b['profile']);self.assertEqual(a['profile'],spectral.PROFILES[d['values'][s,c]])
    self.assertIsNone(spectral.read(m,t,t.fingerprint,'unseen-nonce',r.TARGET_CONTEXTS[0])['vector'])
    self.assertIsNone(spectral.read(m,t,t.fingerprint,r.TARGET_IDENTITIES[0],'unknown-spectrum')['vector'])
  finally:spectral.TARGETS,spectral.CONTEXTS=old
if __name__=='__main__':unittest.main()

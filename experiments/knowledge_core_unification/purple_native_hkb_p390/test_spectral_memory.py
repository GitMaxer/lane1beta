"""Actual three-profile source geometry, no native semantic claim."""
import unittest
from .spectral_memory import *
def vector(p):
 import hashlib,math
 b=hashlib.sha512(p.encode()).digest()
 return tuple((1. if x%2 else -1.)/8 for x in b)
def control(l,r):
 return (l['status'],l['profile'],l['vector'],l.get('source_exemplar'),l['source_authority'],l['execution_permitted'],l['target']['status'],l['target']['identity'],l['target']['pins'],l['target']['request_sha'])==(r['status'],r['profile'],r['vector'],r.get('source_exemplar'),r['source_authority'],r['execution_permitted'],r['target']['status'],r['target']['identity'],r['target']['pins'],r['target']['request_sha'])
def exercise(seed,width,classes=3):
 d=dataset(seed,classes);cases=sorted(d['values']); refs=fixtures(classes)
 m=SpectralMemory.initial(width,classes);t=fit(m,refs,vector);th=t.fingerprint
 frozen=SpectralMemory.initial(width,classes);ft=fit(frozen,refs,vector)
 stats={}
 def panel(name,values,negative=()):
  positive=refused=parity=frozen_refusal=0
  for s,c in cases+list((('unseen-nonce','diffuse'),('alvec','unknown-spectrum')))+[('brinor','polarized')]:
   uncertain=s=='brinor'and c=='polarized'and (positive+refused)==len(cases)+2
   hd=read(m,t,th,s,c,uncertain=uncertain);flat=read(m,t,th,s,c,flat=True,uncertain=uncertain)
   fr=read(frozen,ft,ft.fingerprint,s,c,uncertain=uncertain)
   assert control(hd,flat),(name,s,c,hd,flat)
   parity+=1;assert fr['vector']is None;frozen_refusal+=1
   key=(s,c);expected=values.get(key)
   if expected is not None and key not in negative and not uncertain:
    assert hd['profile']==PROFILES[expected]and hd['vector']is not None and hd['target']['proof'];positive+=1
   else:
    assert hd['vector']is None;refused+=1
   assert not hd['source_authority']and not hd['execution_permitted']
  assert t.fingerprint==th
  stats[name]=dict(positive=positive,refused=refused,exact_flat_parity=parity,frozen_refusal=frozen_refusal)
 panel('initial',{})
 for i in range(0,len(d['acquire']),16):assert m.writes(d['acquire'][i:i+16]).status=='source_and_memory_current'
 panel('acquire',d['values'])
 assert m.writes(d['revise']).status=='source_and_memory_current';panel('revise',d['revised'])
 for s,c in d['revoked']:m.revoke(s,c)
 for s,c,i,r in d['conflict_ops']:m.conflict(s,c,i,r)
 panel('revoke_conflict',d['revised'],d['revoked']+d['conflicts'])
 # Calibration revision invalidates every target, even untouched.
 s,c,p=refs[0];old=next(i for i,x in enumerate(PROFILES) if x==next(e.profile for e in t.exemplars if e.source==s))
 new=next(i for i in enabled(classes)if i!=old);m.writes(((s,c,new,1),))
 for s,c in cases:
  assert read(m,t,th,s,c)['vector']is None and read(m,t,th,s,c,flat=True)['vector']is None
 try:fit(m,refs,vector)
 except ValueError:pass
 else:raise AssertionError('duplicate replacement class must refuse')
 return stats
class TestSpectral(unittest.TestCase):
 def test_triadic_seed_a_256(self):exercise(39111,256)
 def test_triadic_seed_b_512(self):exercise(39131,512)
 def test_triadic_seed_a_512(self):exercise(39111,512)
 def test_triadic_seed_b_256(self):exercise(39131,256)
 def test_binary_is_separate(self):exercise(39111,256,2)
 def test_profile_and_owner_guards(self):
  m=SpectralMemory.initial(256);t=fit(m,fixtures(3),vector)
  with self.assertRaises(ValueError):read(SpectralMemory.initial(256),t,t.fingerprint,'quartz','reference')
  with self.assertRaises(ValueError):read(m,t,'0'*64,'quartz','reference')
  self.assertIsNone(decode_profile(((ATTRIBUTE,8),),((ATTRIBUTE,(0.,1.,0.)),)))
if __name__=='__main__':unittest.main()

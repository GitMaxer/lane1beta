import unittest,itertools,functools
from position_edit_alignment import positions,conservative,EOS
@functools.lru_cache(None)
def distance(a,b):
    if not a:return len(b)
    if not b:return len(a)
    return min(1+distance(a[1:],b),1+distance(a,b[1:]),(a[0]!=b[0])+distance(a[1:],b[1:]))
class PositionAlignment(unittest.TestCase):
 def test_bounded_exhaustive(self):
    strings=[x for n in range(5)for x in itertools.product((1,2,3),repeat=n)]
    for p in strings:
     for t in strings:
        costs=[distance(p,t[:j])for j in range(len(t)+1)];d=min(costs);self.assertEqual(positions(p,t+(EOS,)),(tuple(i for i,c in enumerate(costs)if c==d),d))
 def test_exact_ambiguous_eos_and_repeated(self):
    seq=(7,8,EOS);votes={7:.4,8:.34,EOS:.4*.85**2}
    self.assertEqual(conservative((),[(1,seq,.4)],votes)['votes'],{7:.4})
    self.assertEqual(conservative((7,),[(1,seq,.4)],{8:.4,EOS:.34})['votes'],{8:.4})
    self.assertEqual(conservative((7,8),[(1,seq,.4)],{EOS:.4})['votes'],{EOS:.4})
    self.assertEqual(conservative((99,),[(1,seq,.4)],{8:.4,EOS:.34})['status'],'ambiguous_or_outside_native_horizon')
    self.assertEqual(positions((99,7),seq),((1,),1))
    self.assertEqual(conservative((99,7),[(1,seq,.4)],{EOS:.4})['status'],'ambiguous_or_outside_native_horizon')
    self.assertEqual(positions((EOS,),seq),((),None))
    self.assertEqual(conservative((),[(1,(7,EOS),.4),(2,(8,EOS),.3)],{7:.4,8:.3})['status'],'competing_episode_positions')

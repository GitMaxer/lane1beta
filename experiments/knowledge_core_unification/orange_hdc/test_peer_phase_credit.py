import unittest,hashlib,torch
from pathlib import Path
from peer_phase_credit import peer,PEER_SHA
class PeerMath(unittest.TestCase):
 def test_exact_peer(self):
  self.assertEqual(hashlib.sha256(Path(peer.__file__).read_bytes()).hexdigest(),PEER_SHA);e=-torch.softmax(torch.linspace(-2,2,128),dim=0);e[8]+=1
  a,r=peer.contrast(e,8,127,'ONSET');self.assertTrue(r['modified']);self.assertAlmostEqual(float(a.double().norm()),float(e.double().norm()),places=6);self.assertGreater(float(a[8]-a[127]),float(e[8]-e[127]));
  for role in('CONTINUE','STOP'):b,r=peer.contrast(e,8,127,role);self.assertTrue(torch.equal(e,b));self.assertFalse(r['modified'])
if __name__=='__main__':unittest.main()

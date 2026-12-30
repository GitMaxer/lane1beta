import unittest,hashlib,json,math
from pathlib import Path
import torch,numpy as np
import run_g11 as g11
import source_skew_v35 as c
import panel_v35 as p
import audit_v35 as audit
class Test(unittest.TestCase):
 def test_source_geometry_and_donor_exact(self):
  S,_=p.inventory("M0");chart,flip=c.setup(S);self.assertEqual(flip,{"Monica","Trevor"});self.assertEqual(c.xsha(chart.fixed),audit.J_SHA)
  qlist=[torch.tensor(x,dtype=torch.float32)for x in np.random.default_rng(4481).normal(size=(8,64))]
  keys=[c.source_key(s)for s in S if s.split=="train"];old=g11.transport;before={(i,k,m):old(q,k,m)[0].numpy().tobytes()for i,q in enumerate(qlist)for k in keys for m in ("source_cue","common_cue_sham")}
  prev,meta=c.install(g11,S)
  try:
   count=0;diff=0
   for i,q in enumerate(qlist):
    for k in keys:
     fixed=None
     for m in c.ARMS:
      y,r=g11.transport(q,k,m);self.assertAlmostEqual(r["angle"],.35,places=6);self.assertAlmostEqual(r["norm_after"]/r["norm_before"],1,places=6)
      if m in ("source_cue","common_cue_sham"):self.assertEqual(y.numpy().tobytes(),before[i,k,m])
      if m=="skew_fixed":fixed=y.numpy().tobytes()
      if m=="skew_deranged":diff+=fixed!=y.numpy().tobytes()
      receipt=dict(r,delivered=dict(sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest()));audit.exact_direction(receipt,k,m,q.numpy().astype(np.float64).tolist());count+=1
    for unk in [c.source_key(s)for s in S if s.split=="negative"]:
     for m in c.ARMS:
      y,r=g11.transport(q,unk,m);self.assertEqual(y.numpy().tobytes(),q.numpy().tobytes());self.assertEqual(r["status"],"stock_unknown_no_transport")
   self.assertEqual(count,256);self.assertEqual(diff,32)
  finally:g11.transport=prev
 def test_read_hash_exact_actual_archive(self):
  # Actual prior native V22 source receipt, read-only test of same digest seam.
  path=Path(__file__).resolve().parents[5]/"lane1-hmce-v22-native/results/4073.jsonl"
  if not path.exists():
   self.skipTest("local actual archive absent; use published V22 gzip parts")
  with path.open()as f:
   for l in f:
    x=json.loads(l)
    if x["stage"]=="panel" and x["ranks"][0]["eventful"]:
     hit=[z for z in x["events"]if z["stage"]=="decoder_component"and z["pos"]==0 and audit.native_feature_sha(z["read"])==x["ranks"][0]["feature_sha256"]];self.assertTrue(hit);return
  self.fail("no actual witnessed panel")
 def test_frozen_source_inventory(self):
  S,rs=p.inventory("M0");self.assertEqual(len(S),34);self.assertEqual(len(rs),34);self.assertEqual(len(p.schedule(rs,1)),24)
  for s,x in zip(S,rs):
   self.assertFalse(any(z in s.prompt.lower()for z in p.LABELS))
if __name__=="__main__":unittest.main()

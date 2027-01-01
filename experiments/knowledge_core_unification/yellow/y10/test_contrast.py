import unittest,types
import numpy as np
import torch
from contrast import geo,Frame
import relational_fact_proposal as lp
import panel as rp
class Tests(unittest.TestCase):
    def test_exact_common_purple_block_geometry_and_matched_sham(self):
        gen=torch.Generator().manual_seed(151)
        for role in ('giver','receiver'):
            a=geo.block(role)
            for _ in range(32):
                u=geo.unit(torch.randn(24,generator=gen));v=geo.unit(torch.randn(24,generator=gen));mu=(u+v)/2
                x=torch.randn(64,generator=gen);x[a]=u*.9
                c=geo.contrast(x,role,mu,'center');s=geo.contrast(x,role,mu,'sham')
                self.assertIs(geo.contrast(x,role,mu,'raw'),x)
                outside=torch.ones(64,dtype=torch.bool);outside[a]=False
                self.assertTrue(torch.equal(x[outside],c[outside]));self.assertTrue(torch.equal(x[outside],s[outside]))
                self.assertAlmostEqual(float(geo.unit(c[a])@u),float(geo.unit(s[a])@u),places=5)
                self.assertAlmostEqual(float(c[a].norm()),float(x[a].norm()),places=5)
    def test_frame_stale_center_and_receipt(self):
        from ziwago.organism.trainer_handoff import data_sha256
        r=lp.Registry();q=lp.LiteralOccurrence(rp.SCOPE,'s',0,'q',b'Mia north',0,3,'giver','person','Mia');c=lp.LiteralOccurrence(rp.SCOPE,'s',0,'c',b'Mia north',4,9,'context','place','north');r.add(q);r.add(c)
        f=Frame.__new__(Frame);f.writer=types.SimpleNamespace(registry=r);f.receipts=(q,c);f.centers={'giver':torch.zeros(24),'receiver':torch.zeros(24)};f.pin=data_sha256([f.centers['giver'],f.centers['receiver']])
        a=torch.zeros(64);a[24]=1.;f.groups={('giver','north'):a[24:48].clone()};p=types.SimpleNamespace(cue=q,context=c,context_residual64=a)
        self.assertIs(f.transform(p,a,'raw')[0],a)
        with self.assertRaises(RuntimeError):f.transform(p,a.clone(),'raw')
        f.centers['giver'][0]=1.
        with self.assertRaises(RuntimeError):f.transform(p,a,'raw')
        f.centers['giver'][0]=0.;r.revoke(c.occurrence_id)
        with self.assertRaises(RuntimeError):f.transform(p,a,'raw')
if __name__=='__main__':unittest.main()

import unittest
import torch
from test_scco_integration import reduced,differences
from ziwago.scco.memory_localization import bank,transplant,change_report
from run_localization_20 import collect,dataset,IDS
from run_integration_06 import MODES

class MemoryLocalizationTests(unittest.TestCase):
    def setUp(self):
        self.c=reduced(4013,3,64);MODES['center_fast_gain'].apply_fresh(self.c)
        self.c.life.cfg.ticks_per_token=12;self.c.life.cfg.criticality_control_enabled=False
        self.c.spiking_language_loop.ensure_tokens(IDS);self.initial=bank(self.c)

    def test_selective_transplant(self):
        c=self.c;h=c.spiking_language_loop;h.w_projector.add_(1);h.temporal_encoder.add_(.1)
        a=bank(c);transplant(c,self.initial,['head']);b=bank(c)
        self.assertTrue(torch.equal(b['head'][0],self.initial['head'][0]))
        for n in a:
            if n!='head':self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[n],b[n])))

    def test_prevalidation(self):
        c=self.c;h=c.spiking_language_loop;h.w_projector.add_(1);before=bank(c)
        bad=dict(self.initial);bad['encoder']=(torch.ones(1),self.initial['encoder'][1])
        with self.assertRaises(ValueError):transplant(c,bad,['head','encoder'])
        self.assertEqual(change_report(before,bank(c))['head']['changed'],0)
        with self.assertRaises(ValueError):transplant(c,bad,['head','head'])
        with self.assertRaises(ValueError):transplant(c,bad,['unknown'])

    def test_nonfinite_rejected(self):
        bad=dict(self.initial);bad['head']=(torch.full_like(self.initial['head'][0],float('nan')),)
        with self.assertRaises(ValueError):transplant(self.c,bad,['head'])
        self.assertEqual(change_report(self.initial,bank(self.c))['head']['changed'],0)

    def test_physical_rollback_and_identity(self):
        c=self.c;snap=c.export_runtime_state();rows=dataset(4013)[1][:3]
        a=collect(c,snap,self.initial,(),rows);b=collect(c,snap,self.initial,tuple(self.initial),rows)
        self.assertEqual(differences(a,b),[]);self.assertEqual(differences(snap,c.export_runtime_state()),[])
        self.assertEqual(a['zone'].shape,(3,12*3*64));self.assertEqual(a['mesh'].shape,(3,12*64))

if __name__=='__main__':unittest.main()

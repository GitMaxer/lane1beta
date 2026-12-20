import unittest
import torch
from run_state_coupled_21 import make,collect21,ROUTE,IDS,dataset,bank,change_report,differences
from ziwago.scco.state_coupling import state_bank,state_transplant,head_only_update

class StateCouplingTests(unittest.TestCase):
    def setUp(self):self.c=make(4409)
    def test_selective_state_reset(self):
        c=self.c;a=state_bank(c);p=c.moe_cortex.columns[0].pyr
        p.theta.add_(1);p.ca.add_(2);before=state_bank(c)
        state_transplant(c,a,['excitability']);after=state_bank(c)
        self.assertTrue(torch.equal(after['excitability'][0],a['excitability'][0]))
        self.assertEqual(differences(before['calcium'],after['calcium']),[])
        self.assertEqual(int(c.chemistry.tick),0)
    def test_state_prevalidation(self):
        c=self.c;a=state_bank(c);c.moe_cortex.columns[0].pyr.theta.add_(1);before=state_bank(c)
        bad=dict(a);bad['resources']=(torch.full_like(a['resources'][0],2),a['resources'][1])
        with self.assertRaises(ValueError):state_transplant(c,bad,['excitability','resources'])
        self.assertEqual(differences(before,state_bank(c)),[])
    def test_head_matches_native_projector(self):
        c=self.c;out=c.life.present(c,dataset(4409)[0][0][1],plastic_override=True,route_lock_ids=ROUTE)
        h=c.spiking_language_loop;h.predict(out,IDS);features=h.last_features.clone();old=bank(c)
        h.learn(out,1,IDS);expected=h.w_projector.clone();h.w_projector.copy_(old['head'][0]);before=bank(c)
        head_only_update(h,features,1);self.assertTrue(torch.equal(h.w_projector,expected))
        self.assertTrue(all(v['changed']==0 for k,v in change_report(before,bank(c)).items() if k!='head'))
    def test_virtual_exact_restore(self):
        c=self.c;a=state_bank(c);c.life.present(c,dataset(4409)[0][0][1],plastic_override=False,route_lock_ids=ROUTE)
        orig=c.export_runtime_state();rows=dataset(4409)[1][:3]
        x=collect21(c,orig,rows,a,tuple(a));y=collect21(c,orig,rows,a,tuple(a))
        self.assertEqual(differences(x,y),[]);self.assertEqual(differences(orig,c.export_runtime_state()),[])

if __name__=='__main__':unittest.main()

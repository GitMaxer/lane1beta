import types,unittest
import torch
import apical_witness as a
class Readout:
    def resolve_episode_pole(self,q):return 1,.8
class Owner:
    def __init__(self):self.dendritic_plateau_readout=Readout();self.chemistry=types.SimpleNamespace(tick=7);self.last_selected_ca3_pole_indices=[1];self.last_selected_ca3_pole_resonances=[.9];self.cache=None
    def _language_apical_context(self,q):
        if self.cache is not None:return self.cache
        i,r=self.dendritic_plateau_readout.resolve_episode_pole(q)
        self.cache=dict(pole_idx=i,resonance=r,trace=[8,50256],trace_status='unique');return self.cache
class Apical(unittest.TestCase):
    def test_actual_resolver_and_cache(self):
        c=Owner();q=torch.ones(64)
        with a.scope(c)as d:c._language_apical_context(q);c._language_apical_context(q)
        self.assertEqual(len(d),2);self.assertEqual(d[0]['resolvers'][0]['row'],1);self.assertEqual(d[1]['resolvers'],[]);self.assertEqual(d[0]['trace_sha'],d[1]['trace_sha']);self.assertEqual(d[0]['native_selected_indices'],[1]);self.assertNotIn('_language_apical_context',vars(c));self.assertNotIn('resolve_episode_pole',vars(c.dendritic_plateau_readout))
if __name__=='__main__':unittest.main(verbosity=2)

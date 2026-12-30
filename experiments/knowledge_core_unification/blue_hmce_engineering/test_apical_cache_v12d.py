"""Actual pinned cache and native readout methods, no Flat owner."""
import sys,unittest,copy,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[2]))
import torch
from ziwago.organism import flat as fl
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from apical_cache_v12d import ObserveCache,proof,dependencies,invalidate_derived_cache,semantic_call_signature,data_sha256
class Fixture:
    _language_apical_context=fl.ZiwagoPureSynapticDialogueOrganismV14._language_apical_context
    _language_apical_cache_key=staticmethod(fl.ZiwagoPureSynapticDialogueOrganismV14._language_apical_cache_key)
    _language_apical_memory_stamp=staticmethod(fl.ZiwagoPureSynapticDialogueOrganismV14._language_apical_memory_stamp)
    def __init__(self):
        self.apical_feedback_enabled=True;self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19)
        ro=self.dendritic_plateau_readout;ro.w_ca3_attractors=torch.eye(64)[:1].clone();ro.w_ca3_sdr=torch.zeros((1,2048));ro.w_ca3_salience=torch.ones(1)
        ro.upsert_episode_trace(0,[3,4,5]);ro.apical_min_resonance=.985
        self._apical_episode_cache=None
        self.q=torch.zeros(64);self.q[0]=.99;self.q[1]=math.sqrt(1.-.99**2);self.q/=self.q.norm()
class T(unittest.TestCase):
    def test_exact_native_miss_hit_and_restored_receipt_not_authority(self):
        c=Fixture();log=[]
        with ObserveCache(c,log.append,fixture=True).scope():
            a=c._language_apical_context(c.q);b=c._language_apical_context(c.q)
            self.assertEqual(a,b);self.assertEqual(a['trace'],[3,4,5])
            # Historical copy deliberately keeps exact pointer/value stamp.
            raw=data_sha256(c._apical_episode_cache);c._apical_episode_cache=copy.deepcopy(c._apical_episode_cache)
            self.assertEqual(raw,data_sha256(c._apical_episode_cache));self.assertFalse(proof(c,c.q)['hit_expected'])
            recomputed=c._language_apical_context(c.q);self.assertEqual(recomputed,a)
            c._apical_episode_cache['trace'][0]=99
            recovered=c._language_apical_context(c.q);self.assertEqual(recovered['trace'],[3,4,5])
        self.assertEqual([x['actual_resolve_calls']for x in log],[1,0,1,1])
        self.assertFalse(log[2]['before']['flags']['cache_identity']);self.assertTrue(log[2]['before']['flags']['same_current_memory_stamp'])
        self.assertFalse(log[3]['before']['flags']['same_receipt'])
    def test_version_change_pointer_replacement_and_threshold(self):
        c=Fixture();ro=c.dendritic_plateau_readout;log=[]
        with ObserveCache(c,log.append,fixture=True).scope():
            a=c._language_apical_context(c.q);old=dependencies(c)
            ro.sdr_column_usage.add_(0.);new=dependencies(c)
            self.assertEqual(old['content_sha'],new['content_sha']);self.assertNotEqual(old['raw_memory_stamp'],new['raw_memory_stamp'])
            self.assertFalse(proof(c,c.q)['hit_expected']);self.assertEqual(c._language_apical_context(c.q)['trace'],a['trace'])
            ro.w_ca3_attractors=ro.w_ca3_attractors.clone()
            self.assertFalse(proof(c,c.q)['hit_expected']);self.assertEqual(c._language_apical_context(c.q)['trace'],a['trace'])
            ro.apical_min_resonance=.995;b=c._language_apical_context(c.q);self.assertIsNone(b['pole_idx'])
        self.assertTrue(all(x['actual_resolve_calls']==1 for x in log))
        self.assertEqual(log[0]['dependencies']['content_sha'],log[2]['dependencies']['content_sha'])
    def test_explicit_cold_same_semantics_not_raw_equality(self):
        c=Fixture();log=[]
        with ObserveCache(c,log.append,fixture=True).scope():
            a=c._language_apical_context(c.q);c._language_apical_context(c.q)
        cold=invalidate_derived_cache(c,fixture=True);self.assertNotEqual(cold['raw_cache_before'],cold['raw_cache_after']);self.assertFalse(cold['raw_state_equality_claim'])
        log2=[]
        with ObserveCache(c,log2.append,fixture=True).scope():
            b=c._language_apical_context(c.q);c._language_apical_context(c.q)
        self.assertEqual(a,b);self.assertEqual(semantic_call_signature(log),semantic_call_signature(log2))
    def test_disabled_stock_no_resolver(self):
        c=Fixture();c.apical_feedback_enabled=False;log=[]
        with ObserveCache(c,log.append,fixture=True).scope():
            self.assertIsNone(c._language_apical_context(c.q))
        self.assertEqual(log[0]['actual_resolve_calls'],0)
if __name__=='__main__':unittest.main()

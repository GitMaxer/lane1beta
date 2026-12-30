import json,unittest,torch
from pathlib import Path
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from provenance import Witness
class Bank:
    def __init__(self):
        q=torch.zeros(64);q[0]=1
        self.w_ca3_attractors=torch.stack((q,q));self.w_ca3_salience=torch.tensor([1.,2.]);self.w_ca3_sdr=torch.zeros((2,2048));self.w_ca3_sdr[0,0]=1;self.w_ca3_sdr[1,1]=1;self.sdr_column_usage=torch.ones(2048);self.apical_min_resonance=.8
class Core:
    def __init__(self,ro): self.dendritic_plateau_readout=ro
    def record(self,vecs,res): Flat._record_pole_telemetry_from_vectors(self,vecs,res)
class Tests(unittest.TestCase):
    def setUp(self):
        self.ro=Bank();self.core=Core(self.ro);self.w=Witness(self.ro);sdr=self.ro.w_ca3_sdr[1];self.v,self.info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(self.ro,self.ro.w_ca3_attractors[0],sdr)
        self.assertEqual(self.ro.last_top_pole_idx,1)
    def test_native_duplicate_actual_selected_provenance(self):
        self.core.record([self.v],[self.info[0][0]]);self.assertEqual(self.core.last_selected_ca3_pole_indices,[0]);self.assertEqual(ReadoutMath.resolve_episode_pole(self.ro,self.v)[0],0)
        self.v,self.info=self.w.cleanup(lambda q,sdr:ReadoutMath.clean_up_stimulus_in_ca3_attractor(self.ro,q,sdr),self.ro.w_ca3_attractors[0],self.ro.w_ca3_sdr[1]);self.w.telemetry(self.core,[self.v],[self.info[0][0]],self.core.record);self.assertEqual(self.core.last_selected_ca3_pole_indices,[1]);self.assertEqual(self.core.last_selected_ca3_pole_saliences,[2.]);self.assertEqual(self.core.last_selected_ca3_pole_resonances,[self.info[0][0]])
    def test_cloned_equal_value_has_no_authority(self):
        self.w._capture(self.v,1);self.w.telemetry(self.core,[self.v.clone()],[1.],self.core.record);self.assertEqual(self.core.last_selected_ca3_pole_indices,[0])
    def test_bank_mutation_or_replacement_invalidates(self):
        self.w._capture(self.v,1);self.ro.w_ca3_attractors[0,0]=1.;self.assertIsNone(self.w.selected_row(self.v));self.w._capture(self.v,1);self.ro.w_ca3_attractors=self.ro.w_ca3_attractors.clone();self.assertIsNone(self.w.selected_row(self.v))
    def test_ambiguous_refusal(self):
        self.w._capture(self.v,1);self.w._capture(self.v,0);self.assertIsNone(self.w.selected_row(self.v));self.w.close();self.assertIsNone(self.w.selected_row(self.v))
    def test_other_owner_and_inexact_refused(self):
        self.assertFalse(self.w._capture(self.v+1,1));self.assertFalse(self.w._capture(self.v,-1));self.assertRaises(RuntimeError,self.w.telemetry,Core(Bank()),[self.v],[1.],self.core.record)
if __name__=='__main__': unittest.main(verbosity=2)

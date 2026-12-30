import hashlib,unittest,torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.organism import flat as fm
from address_provenance import AddressProvenance
SRC='literal source proof';SHA=hashlib.sha256(SRC.encode()).hexdigest()
class Fixture:
 apical_feedback_enabled=True
 _record_pole_telemetry_from_vectors=Flat._record_pole_telemetry_from_vectors
 _language_apical_cache_key=staticmethod(Flat._language_apical_cache_key)
 _language_apical_memory_stamp=staticmethod(Flat._language_apical_memory_stamp)
 _language_apical_context=Flat._language_apical_context
 def __init__(self):
  self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8);ro=self.dendritic_plateau_readout
  q=torch.zeros(64);q[0]=1;ro.w_ca3_attractors=torch.stack((q,q));ro.w_ca3_sdr=torch.zeros((2,2048));ro.w_ca3_sdr[0,0]=1.;ro.w_ca3_sdr[1,1]=1.;ro.w_ca3_salience=torch.ones(2);ro.register_episode_trace(0,[5,6]);ro.register_episode_trace(1,[12,13]);self.q=q
 def _prepare_language_query(self,prompt,q):
  ro=self.dendritic_plateau_readout;v,info=ro.clean_up_stimulus_in_ca3_attractor(q,ro.w_ca3_sdr[1]);self._record_pole_telemetry_from_vectors([v],[info[0][0]]);return v,[v],None
 def _language_token_components(self,q,syntax=None):return self._language_apical_context(q if syntax is None else syntax)
class Tests(unittest.TestCase):
 def test_exact_native_selected_row_and_trace(self):
  c=Fixture();v,_,_=c._prepare_language_query(SRC,c.q);self.assertEqual(c.last_selected_ca3_pole_indices,[0]);self.assertEqual(c._language_token_components(v)['pole_idx'],0)
  old=c._apical_episode_cache;admission=fm._APICAL_CACHE_ADMISSIONS.get(c);logs=[]
  with AddressProvenance(c,SHA,logs.append,enable_apical=True).scope():
   v,_,_=c._prepare_language_query(SRC,c.q);self.assertEqual(c.last_selected_ca3_pole_indices,[1]);x=c._language_token_components(v);self.assertEqual(x['pole_idx'],1);self.assertEqual(x['trace'],[12,13]);self.assertIs(c._apical_episode_cache,old);self.assertIs(fm._APICAL_CACHE_ADMISSIONS[c],admission)
  self.assertEqual([r['stage']for r in logs],['selected_provenance','apical_provenance']);self.assertEqual(logs[-1]['native_original_row'],0);self.assertEqual(logs[-1]['witnessed_row'],1)
 def test_optin_apical_off(self):
  c=Fixture();logs=[]
  with AddressProvenance(c,SHA,logs.append).scope():
   v,_,_=c._prepare_language_query(SRC,c.q);self.assertEqual(c._language_token_components(v)['pole_idx'],0)
  self.assertEqual(len(logs),1)
 def test_stale_bank_fallback(self):
  c=Fixture();logs=[]
  with AddressProvenance(c,SHA,logs.append,enable_apical=True).scope():
   v,_,_=c._prepare_language_query(SRC,c.q);c.dendritic_plateau_readout.w_ca3_attractors[0,0]=1.;self.assertEqual(c._language_token_components(v)['pole_idx'],0)
  self.assertEqual(len(logs),1)
 def test_syntax_below_native_threshold(self):
  c=Fixture();logs=[];syntax=torch.zeros(64);syntax[1]=1.
  with AddressProvenance(c,SHA,logs.append,enable_apical=True).scope():
   v,_,_=c._prepare_language_query(SRC,c.q);self.assertIsNone(c._language_token_components(v,syntax)['pole_idx'])
  self.assertEqual(len(logs),1)
 def test_wrong_source_and_other_token(self):
  c=Fixture();logs=[]
  with AddressProvenance(c,SHA,logs.append,enable_apical=True).scope():
   self.assertRaises(RuntimeError,c._prepare_language_query,'wrong',c.q);v,_,_=c._prepare_language_query(SRC,c.q);x=v.clone();x[1]=.003;self.assertEqual(c._language_token_components(x)['pole_idx'],0)
  self.assertEqual(len(logs),1)
 def test_changed_preparation_refuses(self):
  c=Fixture();logs=[]
  with AddressProvenance(c,SHA,logs.append,enable_apical=True).scope()as w:
   v,_,_=c._prepare_language_query(SRC,c.q);w.prepare_result((v.clone(),[v.clone()],None));self.assertIsNone(w.valid());self.assertEqual(c._language_token_components(v)['pole_idx'],0)
  self.assertEqual(len(logs),1)
if __name__=='__main__':unittest.main(verbosity=2)

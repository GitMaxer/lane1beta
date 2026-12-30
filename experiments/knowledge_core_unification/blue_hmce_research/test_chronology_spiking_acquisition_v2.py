import copy,unittest,types
import torch
from chronology_spiking_acquisition_v2 import ActualTeacherSourceScope,PrePredictionScope,prediction_quiescent
from chronology_spiking_acquisition import source_fingerprint,prep_options_scope,RouteRefused
from test_chronology_typed_filter import MultiFixture,SOURCE,Flat
from source_qualified_dedup_v2 import G13cV2Scope
from chronology_typed_filter import EventClauseFilterScope
from test_source_qualified_dedup import ledger
from chronology_native_bridge import tensor,hook
from ziwago.app.data import TokenizedDialogPair

class LoopFixture:pass
class NativeOrderingFixture(MultiFixture):
 """Pinned native prepare/query/selection/decoder/concept methods; simulated trainer entry, physical events and teacher component, never actual owner."""
 _prepare_language_query=Flat._prepare_language_query;_language_concept_labels=Flat._language_concept_labels;QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES;_record_pole_telemetry_from_vectors=Flat._record_pole_telemetry_from_vectors
 def __init__(self,s):
  super().__init__(s);self.s=s;self.events=[];self.components_called=0;self.spiking_language_loop=LoopFixture();self.spiking_language_loop.detail_pending=None;ro=self.dendritic_plateau_readout;ro.w_ca3_attractors=torch.cat([ro.w_ca3_attractors,torch.eye(64)[3:12]],dim=0);ro.w_ca3_salience=torch.ones(12);ro.w_ca3_sdr=torch.zeros((12,2048));ro.sdr_column_usage=torch.zeros(2048);ro.w_episode_trace=torch.empty((0,2),dtype=torch.int32);ro.w_episode_trace_len=torch.empty(0,dtype=torch.int32);ro.w_ca3_episode_links={};ro.episode_trace_status=lambda i:'missing';
  # Override parent instance fixture lambda to invoke exact native telemetry from selected vectors.
  del self._record_pole_telemetry_from_vectors
 def decode_tokens(self,ids):return ''.join(self.decode_token(t)for t in ids)
 def _single_tick_cortical_step(self,q,**kw):self.events.append(dict(stage='physical',prep=True,input=tensor(q)));return super()._single_tick_cortical_step(q,**kw)
 _cortical_step=_single_tick_cortical_step
 def _language_token_components(self,q,prefix,pos):self.components_called+=1;return 'simulated component; no native prediction issued'
 def _train_wave_with_neuromodulator_reward(self,pairs,*a,**kw):
  # Same pinned native Pair consumption and actual prepare/decode call order.
  p=pairs[0];s_ids=p.stimulus_ids;prompt=self.decode_tokens(s_ids).strip();q,poles,_=self._prepare_language_query(prompt,torch.eye(64)[0],fast=True,hippocampal_learning_override=False,query_preparation_mode='native');self.events.append(dict(stage='selected_query',q=tensor(q),poles=[tensor(x)for x in poles],indices=list(self.last_selected_ca3_pole_indices)));q=self._decoder_query(q,poles);return self._language_token_components(q,[],0)

def fixture_run(mode='source_qualified',v2=True,tamper=None,alter_before_prediction=False):
 c=NativeOrderingFixture(SOURCE);l=ledger(SOURCE);l.rows.update({i:{'fixture-other-'+str(i)}for i in range(2,12)});mem=source_fingerprint(c.dendritic_plateau_readout,l);fl=[];sc=[];po=[];pre=[];p=TokenizedDialogPair('fixture/'+SOURCE['source_id'],list(SOURCE['bpe']['ids']),[1],1.,split='train');oldprep=c._prepare_language_sequence
 def cap(q,poles=None,*a,**kw):
  c.events.append(dict(stage='preparation',q=tensor(q),poles=[tensor(x)for x in poles]));return oldprep(q,poles,*a,**kw)
 if tamper:tamper(p)
 import contextlib
 with contextlib.ExitStack()as stack:
  stack.enter_context(EventClauseFilterScope(c,SOURCE,'full_descriptive',fl.append).scope());stack.enter_context(hook(c,'_prepare_language_sequence',cap));stack.enter_context(prep_options_scope(c,po.append));stack.enter_context(G13cV2Scope(c,SOURCE,l,sc.append,mode).scope());pair_scope=ActualTeacherSourceScope(c,SOURCE,pre.append);guard=None
  if v2:
   stack.enter_context(pair_scope.scope());guard=PrePredictionScope(c,SOURCE,l,mem,sc,c.events,po,mode,pair_scope,pre.append)
   if alter_before_prediction:
    old=c._language_token_components
    def corrupt(q,prefix,pos):return old(q,prefix,pos)
    # Corrupt source authority before preprediction check by making selected metadata foreign.
    og=guard.scope
    @contextlib.contextmanager
    def altered():
     with og():
      pred=c._language_token_components
      def foreign(q,prefix,pos):
       if alter_before_prediction=='q':return pred(q.roll(1),prefix,pos)
       if alter_before_prediction=='reshape':return pred(q.reshape(8,8),prefix,pos)
       if alter_before_prediction=='pair_ids':pair_scope.pair.stimulus_ids[0]=0;return pred(q,prefix,pos)
       sel=next(r for r in c.events if r['stage']=='selected_query');sel['indices'][0]=11;return pred(q,prefix,pos)
      with hook(c,'_language_token_components',foreign):yield
    stack.enter_context(altered())
   else:stack.enter_context(guard.scope())
  try:c._train_wave_with_neuromodulator_reward([p],training_modules=('spiking',));error=None
  except RouteRefused as e:error=str(e)
 return c,sc,po,pre,guard,error

class Tests(unittest.TestCase):
 def test_actual_native_prepare_order_before_after_v2_fixture(self):
  c,sc,po,pre,g,e=fixture_run(v2=False);self.assertIsNone(e);self.assertEqual(len(po[0]['actual_poles']),1);di=next(i for i,r in enumerate(sc)if r['stage']=='g13c_duplicate_decision');self.assertTrue(all(i>di for i,r in enumerate(sc)if r['stage']=='chronology_full_bpe'))
  c,sc,po,pre,g,e=fixture_run();self.assertIsNone(e);self.assertEqual(len(po[0]['actual_poles']),2);self.assertEqual(c.components_called,1);self.assertEqual(len(g.guards),1);di=next(i for i,r in enumerate(sc)if r['stage']=='g13c_duplicate_decision');self.assertTrue(any(i<di and r['stage']=='chronology_full_bpe'and r['exact']for i,r in enumerate(sc)));self.assertEqual(g.guards[0]['route']['physical_order'],[0,1]);self.assertEqual(pre[0]['actual_pair_stimulus_ids'],pre[0]['actual_native_encode_ids']);self.assertTrue(prediction_quiescent(c.spiking_language_loop,'fixture')[0])
 def test_actual_reverse_native_motor_package_fixture(self):
  c,sc,po,pre,g,e=fixture_run(mode='order_sham');self.assertIsNone(e);self.assertEqual(g.guards[0]['route']['physical_order'],[1,0]);sel=next(r for r in sc if r['stage']=='chronology_selected');self.assertEqual([x['sha256']for x in po[0]['actual_poles']],[x['sha256']for x in sel['selected']][::-1]);self.assertEqual(c.events[3]['input']['sha256'] if c.events[3]['stage']=='physical'else po[0]['native_derived_motor']['sha256'],po[0]['native_derived_motor']['sha256'])
 def test_pair_identity_stimulus_tampering_refused_before_actual_prediction(self):
  for tamper in (lambda p:p.stimulus_ids.__setitem__(0,0),lambda p:setattr(p,'source_dataset','wrong/unknown')):
   c,sc,po,pre,g,e=fixture_run(tamper=tamper);self.assertIsNotNone(e);self.assertEqual(c.components_called,0);self.assertEqual(len(c.events),0);self.assertTrue(prediction_quiescent(c.spiking_language_loop,'fixture refusal')[0])
 def test_foreign_selected_route_refused_before_prediction_credit(self):
  for tamper in (True,'q','reshape','pair_ids'):
   c,sc,po,pre,g,e=fixture_run(alter_before_prediction=tamper);self.assertIsNotNone(e);self.assertIn('pre-prediction',e);self.assertEqual(c.components_called,0);self.assertEqual(g.guards,[]);self.assertTrue(prediction_quiescent(c.spiking_language_loop,'fixture refusal')[0])
 def test_true_stock_subset_and_decoder_q_binding_fixture(self):
  c,sc,po,pre,g,e=fixture_run(mode='stock');self.assertIsNone(e);self.assertEqual(len(po[0]['actual_poles']),1);self.assertEqual(g.guards[0]['route']['physical_order'],'native_stock');self.assertEqual(g.guards[0]['actual_teacher_q_sha'],next(r for r in sc if r['stage']=='chronology_decoder_stock')['actual']['sha256'])
if __name__=='__main__':unittest.main()

import json,unittest,copy
from pathlib import Path
import torch
from event_only_admission import inventory,qualify_event,admit_actual,EventLedger,EventBankBeforeImage,tensor,digest,ledger_route_join
from chronology_native_bridge import protected
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
PACKET=json.loads(Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());ROWS=inventory(PACKET)

def fixture(s,q,ro,ids=None):
 """Explicit synthetic receipt fixture; no Flat owner or physical claim."""
 full=s['standalone_bpe']['ids'];ret=list(full)if ids is None else list(ids);motor=torch.nn.functional.normalize(torch.roll(q,shifts=1,dims=-1),p=2,dim=-1);sd=ro._compute_cortical_sdr2048(ret,normalize=False);rr=tensor(q);ev=[dict(stage='raw_query',prompt=s['raw'],vector=rr),dict(stage='stimulus_vector',ids=ret,vector=rr),dict(stage='ca3_cleanup',q=rr,pole=rr,sdr=tensor(sd),no_match=True,candidates=[]),dict(stage='preparation',q=rr,poles=[rr]),dict(stage='selected_query',q=rr,poles=[rr])]
 for i,v in enumerate((q,motor),1):ev.append(dict(stage='physical',tick=i,prep=True,position=None,input=tensor(v),mesh=tensor(torch.zeros(4)),router=tensor(v),spikes=tensor(torch.zeros(4)),weights=tensor(torch.ones(4)),winner=tensor(torch.zeros(4,dtype=torch.int64)),final=tensor(torch.zeros(4,dtype=torch.int64))))
 return ev
class Tests(unittest.TestCase):
 def make(self):return DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,max_pos=64,seed=3711)
 def qualify(self,s,q,ro,ids=None):return qualify_event(s,s['standalone_bpe']['ids'],s['raw'],fixture(s,q,ro,ids),0,2,'owner','owner','W','W')
 def test_source_inventory(self):self.assertEqual(len(ROWS),12);self.assertEqual(len({x['event_key']for x in ROWS}),12);self.assertEqual([x['position']for x in ROWS],list(range(2))*6)
 def test_actual_writer_append_merge_restore(self):
  ro=self.make();im=EventBankBeforeImage(ro);ledger=EventLedger();ev=[];q=torch.eye(64)[0];r=torch.eye(64)[1];a=self.qualify(ROWS[0],q,ro);b=self.qualify(ROWS[1],r,ro);c=self.qualify(ROWS[2],q,ro);self.assertIsNotNone(a);self.assertIsNotNone(b);self.assertIsNotNone(c)
  self.assertEqual(admit_actual(ro,a,ledger,ev.append,1),0);self.assertEqual(admit_actual(ro,b,ledger,ev.append,2),1);self.assertEqual(admit_actual(ro,c,ledger,ev.append,3),0);self.assertTrue(ev[2]['merged']);self.assertFalse(ledger.authority(0,a.source['event_key']));self.assertTrue(ledger.authority(1,b.source['event_key']));self.assertTrue(all(x['response_content_ids']==[]for x in ev));source=next(x for x in PACKET['rows']if x['source_id']==ROWS[0]['parent_source']);self.assertEqual(ledger_route_join(source,[],{},ledger)['reason'],'missing_or_ambiguous_admitted_event_row');im.restore();self.assertEqual(ro.w_ca3_attractors.shape[0],0)
 def test_wrong_physical_no_admission(self):
  ro=self.make();s=ROWS[0];q=torch.eye(64)[0];ev=fixture(s,q,ro);ev[-2]['input']=tensor(torch.eye(64)[2]);self.assertIsNone(qualify_event(s,s['standalone_bpe']['ids'],s['raw'],ev,0,2,'a','a','w','w'))
 def test_missing_event_label_no_admission(self):
  ro=self.make();s=ROWS[0];q=torch.eye(64)[0];ids=list(s['standalone_bpe']['ids']);site=protected(s['source_event'],ids)['fields']['label']['expected_sites'][0];del ids[site];self.assertIsNone(self.qualify(s,q,ro,ids));self.assertEqual(len(ro.w_ca3_attractors),0)
 def test_tampered_receipt_refuses(self):
  ro=self.make();s=copy.deepcopy(ROWS[0]);a=self.qualify(s,torch.eye(64)[0],ro);a.actual_q[0]=0.;self.assertIsNotNone(a)
  with self.assertRaises(RuntimeError):admit_actual(ro,a,EventLedger(),lambda z:None,1)
  self.assertEqual(len(ro.w_ca3_attractors),0)
if __name__=='__main__':unittest.main()

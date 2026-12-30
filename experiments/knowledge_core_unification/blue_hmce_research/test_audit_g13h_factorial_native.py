"""Archived exact G13e native physical input audit fixtures, no native owner.
Crossed fixture changes only declared third CAP input/receipts deliberately,
not physiology. It tests bookkeeping and adversarial refusal, never efficacy.
"""
import argparse,copy,json,sys,unittest
from pathlib import Path
import torch
from chronology_motor_factorial import CELLS,assignment,paired_inventory,plan
from chronology_native_bridge import tensor
from event_only_admission import EventLedger
from audit_g13h_factorial_native import D,qualify_panel,diag_source_cell,native_v,feature_panel
from audit_r18_actual_chronology_trajectory import PINNED
import hashlib
ARCH=None
TARGET_FREE=None
PACK=json.loads((D/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());SOURCES={r['source_id']:r for r in PACK['rows']}

def load():
 h=hashlib.sha256();l=EventLedger();row={};pan={}
 with ARCH.open('rb') as f:
  for line in f:
   h.update(line);r=json.loads(line)
   if r['stage']=='event_admission_write':l.rows.setdefault(r['row'],set()).add(r['event_key']);l.exposures.append((r['source'],r['row'],r['observation_sha']));row[r['row']]=r['actual_pole_after'];assert l.sha()==r['ledger_sha']
   if r['stage']=='panel' and r['arm'] in ('baseline_ordered','ordered_reverse_view'):pan[r['arm'],r['key']]=r
 assert h.hexdigest()==PINNED['e'] and len(row)==12;return l,row,pan

def fixture(r,source,cell,bare=False):
 z=copy.deepcopy(r);a=assignment(source,cell);z.update(cell=cell,bare=bare,assignment=a,source_sha=source['raw_sha'],targets_supplied=0,motor=[])
 if bare:return z
 sel=next(x for x in z['chronology'] if x['stage']=='chronology_selected');p=sel['selected'];pv=[native_v(x)for x in p];fw,orig,actual,mot,geo=plan(pv,a);pp=[x for x in z['events']if x['stage']=='physical'and x['prep']];before=[tensor(x)for x in fw+[orig]];after=[tensor(x)for x in fw+[actual]];assert [x['input']for x in pp]==before
 # Deliberately altered local fixture receipt for crossing; never a live observed motor result.
 pp[2]['input']=after[2];z['motor']=[dict(stage='G13H_actual_forwarded_step',assignment=a,position=i,original=x,forwarded=y,expert_names=[])for i,(x,y)in enumerate(zip(before,after))]+[dict(stage='G13H_factorial_receipt',assignment=a,rows=sel['rows'],current_event_poles=p,current_event_motors=[tensor(x)for x in mot],native_proposed_motor=tensor(orig),actual_forwarded_motor=tensor(actual),original_and_forwarded=[[x['sha256'],y['sha256']]for x,y in zip(before,after)],geometry=geo,concepts=list(z['prep_options'][0]['concepts']or[]),qualified=True,decoder_sum_modified=False,writer=False)]
 return z

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1);cls.l,cls.row,cls.pan=load()
 def test_archived_real_natural_source_proofs(self):
  for s in [x for p in paired_inventory(PACK)for x in p]:
   z=fixture(self.pan['baseline_ordered',s['source_id']],s,diag_source_cell(s),True);p=qualify_panel(z,s,self.l,self.row);self.assertTrue(p['qualified'],p)
 def test_all_four_crossed_and_reverse_schema_receipts(self):
  for s in [x for p in paired_inventory(PACK)for x in p]:
   for cell in CELLS:
    a=assignment(s,cell);arm='baseline_ordered'if a['native_source_order']else'ordered_reverse_view';z=fixture(self.pan[arm,s['source_id']],s,cell);p=qualify_panel(z,s,self.l,self.row);self.assertTrue(p['qualified'],p)
 def test_tamper_source_motor_row_and_decoder_refusal(self):
  s=paired_inventory(PACK)[0][0];cell=next(k for k in CELLS if assignment(s,k)['native_source_order']and not assignment(s,k)['native_diagonal']);z=fixture(self.pan['baseline_ordered',s['source_id']],s,cell)
  for tag in ('third_foreign','same_byte_reshape','wrong_cleanup_row','wrong_selected','wrong_decoder','wrong_assignment','forwarded_step_wrong'):
   b=copy.deepcopy(z);pp=[x for x in b['events']if x['stage']=='physical'and x['prep']];sc=b['chronology'];
   if tag=='third_foreign':pp[2]['input']=pp[0]['input']
   if tag=='same_byte_reshape':pp[2]['input']['shape']=[1,64]
   if tag=='wrong_cleanup_row':next(x for x in sc if x['stage']=='chronology_clause_cleanup')['row']=999
   if tag=='wrong_selected':next(x for x in b['events']if x['stage']=='selected_query')['indices'].reverse()
   if tag=='wrong_decoder':next(x for x in sc if x['stage']=='chronology_decoder')['actual']['shape']=[1,64]
   if tag=='wrong_assignment':b['assignment']['motor_ordinal']=1-b['assignment']['motor_ordinal']
   if tag=='forwarded_step_wrong':next(x for x in b['motor']if x['stage']=='G13H_actual_forwarded_step'and x['position']==2)['forwarded']=pp[0]['input']
   self.assertFalse(qualify_panel(b,s,self.l,self.row)['qualified'],tag)
 def test_factorial_effects_and_abstention(self):
  import numpy as np
  from audit_g13h_factorial_native import summarize_panels,factorial_effects
  rows={};ps=paired_inventory(PACK)
  for x,y in ps:
   for s in (x,y):
    for cell in CELLS:
     order=1 if cell.startswith('AB')else -1;motor=1 if cell.endswith('_A')else -1;pole=['A','B']if order==1 else['B','A'];z=np.array([1.,order*.3,motor*.2,order*motor*.1],dtype=np.float32);p=dict(qualified=True,source_rows=[0,1]if s is x else[1,0],ordered_poles=pole,motor='A'if motor==1 else'B',decoder='same',concepts=['same']);f=dict(event=True,read=z,read_sha=str(z),score=z,score_sha=str(z),decisions=[1],ticks=4,prep_physical=[dict(order=order,i=i)for i in range(3)],first_physical=[dict(spikes=1)]);rows[cell,s['source_id']]=dict(proof=p,feature=f)
  cs,cr=summarize_panels(rows,ps);effects=factorial_effects(rows,ps,cs);self.assertEqual(len(cs),60);self.assertEqual(len(cr),24);self.assertTrue(effects['fit_cal_order_gate']and effects['fit_cal_motor_gate']);a=effects['source_effects'][0]['read_effects'];self.assertGreater(a['order'],a['motor']);self.assertGreater(a['motor'],a['interaction']);bad=rows['AB_A',ps[2][0]['source_id']]['feature'];bad['event']=False;bad['read']=None;cs,_=summarize_panels(rows,ps);effects=factorial_effects(rows,ps,cs);self.assertFalse(effects['fit_cal_order_gate']);self.assertFalse(effects['fit_cal_motor_gate']);self.assertIsNone(next(x for x in effects['source_effects']if x['source']==ps[2][0]['source_id'])['read_effects'])
 def test_actual_target_free_full_vocab_and_physical_receipts(self):
  from audit_r18_actual_chronology_trajectory import typed_sha
  h=hashlib.sha256();n=0
  with TARGET_FREE.open('rb') as f:
   for line in f:
    h.update(line);z=json.loads(line)
    if z['stage']!='panel' or z['arm']!='full_descriptive':continue
    rank=z['ranks'][0];rr=[x['read']for x in z['events']if x['stage']=='decoder_component'and x['pos']==0 and x['prefix']==[] and typed_sha(x['read'])==rank['feature_sha256']];z['committed_first_read']=dict(read_sha=rr[-1]['sha256'],feature_sha=rank['feature_sha256'],matching_windows=len(rr)) if rank['eventful']and rr else None
    self.assertIsNotNone(feature_panel(z));n+=1
    altered=copy.deepcopy(z);altered['ranks'][0]['target']=123
    with self.assertRaises((RuntimeError,ValueError)):feature_panel(altered)
  self.assertEqual(h.hexdigest(),'743179a785a232748b9368ccb2df44e452a4f18c2588e2c4f5973f200f86768e');self.assertEqual(n,12)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--target-free',type=Path,required=True);a=p.parse_args();ARCH=a.archive;TARGET_FREE=a.target_free;unittest.main(argv=[sys.argv[0]])

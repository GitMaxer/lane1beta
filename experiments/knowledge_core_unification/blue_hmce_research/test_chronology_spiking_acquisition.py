import copy,gzip,json,subprocess,unittest,types
from pathlib import Path
import torch
import run_native as rn
from chronology_spiking_acquisition import *
from event_only_admission import EventLedger
from test_chronology_native_bridge import FakeCore,SOURCE,PACKET
from source_protocol_common import canonical
D=Path(__file__).parent
class Tests(unittest.TestCase):
 def test_predeclared_actual_authority_choice(self):
  a=json.loads((D/'G13D_3663_AUDIT.json').read_text());z=verify_authority_choice(a);self.assertEqual(z['input_mode'],'full_descriptive');x=copy.deepcopy(a);x['summary']['full_descriptive']['actual_rows']=11
  with self.assertRaises(RuntimeError):verify_authority_choice(x)
 def test_teacher_design_and_scope_native_code(self):
  sm,tr,first,base,last=source_design(PACKET);self.assertEqual(len(tr),8);self.assertEqual(len(first),24);self.assertEqual(len(base),len(last));self.assertTrue(all(r['group']<4 and r['bits'][1:]==[0,0]for r in tr));self.assertEqual(len({r['source_id']for w in range(1,7)for r in teacher_schedule(tr,w)}),8);self.assertTrue(all(set(r['source_id']for r in teacher_schedule(tr,w))==set(r['source_id']for r in tr)for w in range(1,7)));self.assertTrue(all(visible_teacher(r)==r['ordered_events'][0 if r['bits'][2]==0 else 1]['label'] and visible_teacher(r) in r['raw']for r in first+last));_,pins=compile_spiking_train(rn.ar.train);self.assertEqual(pins['native_module_selection'],['spiking']);self.assertNotEqual(pins['native_train_sha'],pins['spiking_only_train_sha'])
 def test_exact_fingerprint_mutation_refusal_fixture(self):
  ro=types.SimpleNamespace(**{k:torch.zeros((12,2))for k in SOURCE_MEMORY_FIELDS},w_ca3_episode_links={},episode_trace_status=lambda i:'missing');l=EventLedger();l.rows={i:{str(i)}for i in range(12)};p=source_fingerprint(ro,l);self.assertEqual(assert_source_authority(ro,l,p),p);ro.w_ca3_sdr[0,0]=1
  with self.assertRaises(RuntimeError):assert_source_authority(ro,l,p)
  ro.w_ca3_sdr[0,0]=0;ro.w_ca3_sdr=ro.w_ca3_sdr.reshape(6,4)
  with self.assertRaises(RuntimeError):assert_source_authority(ro,l,p)
 def test_actual_native_derived_motor_and_concepts_fixture(self):
  c=FakeCore(SOURCE);q=torch.eye(64)[0];p=[q,torch.eye(64)[1]];logs=[]
  with prep_options_scope(c,logs.append):c._prepare_language_sequence(q,p,fast=True,concepts=['literal-fixture'],hippocampal_learning_override=False)
  r=logs[0];self.assertEqual(r['concepts'],['literal-fixture']);self.assertIs(r['hippocampal_learning_override'],False);self.assertEqual(r['native_derived_motor']['sha256'],digest(c.steps[-1]));self.assertEqual(len(c.steps),3)
 def test_actual_archived_full_route_guard_no_owner(self):
  # Lossless actual G13d native archive, no fabricated physical read or new owner.
  parts=sorted((D/'results').glob('G13D_3663_RAW.jsonl.gz.part*'));self.assertEqual(len(parts),6);l=EventLedger();m=None;p=None
  proc=subprocess.Popen(['cat',*[str(x)for x in parts]],stdout=subprocess.PIPE)
  with gzip.GzipFile(fileobj=proc.stdout)as f:
   for line in f:
    r=json.loads(line)
    if r['stage']=='event_admission_write'and r['mode']=='full_descriptive':l.rows.setdefault(r['row'],set()).add(r['event_key']);l.exposures.append((r['source'],r['row'],r['observation_sha']))
    if r['stage']=='memory_admission_terminal'and r['mode']=='full_descriptive':m=r
    if r['stage']=='panel'and r['arm']=='full_descriptive'and p is None:p=r
  proc.stdout.close();self.assertEqual(proc.wait(),0);self.assertEqual(l.sha(),m['ledger']);s=next(x for x in PACKET['rows']if x['source_id']==p['key']);proof=teacher_route_guard(s,p['chronology'],p['events'],l,'source_qualified');self.assertTrue(proof['qualified']and proof['typed_cleanup']);from run_g13e_native import committed_first_read;self.assertIsNotNone(committed_first_read(p));x=copy.deepcopy(p['chronology']);a=next(r for r in x if r['stage']=='chronology_full_bpe');a['actual_ids']=a['actual_ids'][1:]
  with self.assertRaises(RouteRefused):teacher_route_guard(s,x,p['events'],l,'source_qualified')
  e=copy.deepcopy(p['events']);q=next(r for r in e if r['stage']=='selected_query');q['indices'][0]=(q['indices'][0]+2)%12
  with self.assertRaises(RouteRefused):teacher_route_guard(s,p['chronology'],e,l,'stock')
  e=copy.deepcopy(p['events']);q=next(r for r in e if r['stage']=='preparation');q['poles'].reverse();q['q']=q['poles'][0]
  with self.assertRaises(RouteRefused):teacher_route_guard(s,p['chronology'],e,l,'source_qualified')
 def test_expression_partition_and_pair_fixture(self):
  from run_g13e_native import expression_summary
  _,_,first,_,_=source_design(PACKET);rows={r['source_id']:dict(key=r['source_id'],group=r['group'],bits=r['bits'],exact=True,ranks=[],qualified_route=True,qualified_physical_authority=True,committed_first_read={},expected=[1,50256])for r in first};b={k:dict(r,exact=False)for k,r in rows.items()};s=expression_summary(b,rows);self.assertEqual({k:v['n']for k,v in s.items()},{'train_direct':8,'held_template':8,'held_ref':4,'held_ref_template':4,'held_all':16,'all':24});self.assertEqual(s['held_all']['both_ab_ba_exact_pairs'],8);self.assertEqual(s['all']['new_exact'],24)
if __name__=='__main__':unittest.main()

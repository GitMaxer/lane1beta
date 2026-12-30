"""Detached review regression; optional prior G13d raw used only as schema fixture.
No G13f actual result is generated or written by this test.
"""
import argparse,copy,json,unittest
from pathlib import Path
import torch
from audit_g13f_marker_native import *
from query_marker_motor import motor_transport

def fixture(raw,vocab):
 p=json.loads(PACKET.read_text());src={x['source_id']:x for x in p['rows']};obs=[];writes=[];start=None;d=None
 with raw.open() as f:
  for l in f:
   x=json.loads(l)
   if x['stage']=='start':start=x
   if x.get('mode')=='full_descriptive' and x['stage']=='event_admission_write':writes.append(x)
   if x['stage']=='panel' and x.get('arm')=='full_descriptive':d=x;break
 assert len(writes)==12 and d is not None
 source=src[d['key']];l=lexical(source,ASCII_BPE(vocab));poles=single(d['chronology'],'chronology_selected')['selected'];motor=typed(torch.nn.functional.normalize(vec(poles[-1]).roll(1),dim=-1));r=copy.deepcopy(d);r.update(mode='stock',bits=source['bits'],source_sha=source['raw_sha'],targets_supplied=0,qualified_motor_physical_join=True);common=dict(owner=d['owner_after'],W=d['W_after'],tick=0,codebook_sha='simulated_codebook');r['ledger_after']=writes[-1]['ledger_sha'];c=single(d['chronology'],'chronology_decoder');rank=d['ranks'][0];read=[x for x in d['events']if x['stage']=='decoder_component'and x['pos']==0 and tensor_native_sha(tensor(x['read']),x['read']['shape'],x['read']['dtype'])==rank['feature_sha256']];r['committed_first_read']=dict(feature_sha=rank['feature_sha256'],read_sha=read[-1]['read']['sha256'])if rank['eventful']else None
 r['prep_options']=[dict(actual_poles=poles,concepts=['fixture'])];plan=poles+[motor];r['motor']=[dict(stage='G13F_actual_forwarded_step',position=i,original=v,forwarded=v)for i,v in enumerate(plan)]+[dict(stage='G13F_motor_receipt',qualified=True,writer=False,decoder_sum_modified=False,mode='stock',codebook_sha=common['codebook_sha'],source=l|{'source_receipt_sha':single(d['chronology'],'g13c_v2_source_span')['receipt']['receipt_sha']},rows=single(d['chronology'],'chronology_selected')['rows'],original_motor=motor,forwarded_motor=motor,geometry={'actual_sha':motor['sha256']},original_and_forwarded=[[v['sha256'],v['sha256']]for v in plan],concepts=['fixture'])];common['codes']=[];return r,source,l,common,dict(W=d['W_after']),writes,{x['event_key']:x['row']for x in writes}

class Tests(unittest.TestCase):
 def test_exact_independent_motor(self):
  g=torch.Generator().manual_seed(7);m=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0)
  for mode in ('marker','common','orthogonal'):
   direction=deterministic(m)if mode=='orthogonal'else torch.randn(64,generator=g)
   z,diag=motor_transport(m,direction,mode);self.assertEqual(typed(z),typed(recreated(m,direction)))
 def test_actual_donor_schema_fixture(self):
  if not DONOR:self.skipTest('optional actual G13d donor only for schema fixture')
  fields=fixture(*DONOR);out=panel(*fields);self.assertTrue(out['qualified']);self.assertGreaterEqual(out['all_ranks'],1)
  for attack in ('foreign motor','foreign row','score tamper'):
   r,*rest=copy.deepcopy(fields)
   if attack=='foreign motor':next(x for x in r['motor']if x['stage']=='G13F_actual_forwarded_step'and x['position']==2)['forwarded']=r['motor'][0]['forwarded']
   if attack=='foreign row':next(x for x in r['motor']if x['stage']=='G13F_motor_receipt')['rows'].reverse()
   if attack=='score tamper':r['ranks'][0]['score_f32_sha256']='0'*64
   with self.assertRaises(RuntimeError):panel(r,*rest)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--donor',type=Path);p.add_argument('--vocab',type=Path);a=p.parse_args();DONOR=(a.donor,a.vocab)if a.donor else None;torch.set_num_threads(1);unittest.main(argv=[__file__])

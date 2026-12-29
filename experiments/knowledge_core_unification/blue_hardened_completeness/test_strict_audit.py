import copy,gzip,hashlib,json,tempfile,unittest
from pathlib import Path
from strict_audit import archive,complete_arm,key_inventory,teacher_inventory,new_arm

def complete_fixture():
 cases={}
 for family,prefix in [('A',''),('B','B-')]:
  for split,n in [('train',16),('heldout',8)]:
   for i in range(n):
    k=f'{prefix}{split}-{i}';cases[k]=dict(key=k,split=split,response='Jane',response_ids=[17])
 for i in range(3):cases[f'negative-{i}']=dict(key=f'negative-{i}',split='negative',response=None,response_ids=[])
 a=new_arm();anchor=dict(owner='initial',sidecar='sidecar',bank='bank',W='W_A');aq=dict(clock=960)
 a['start']=dict(owner='initial',sidecar='sidecar',clock=960);a['panels']=[dict(key=k,tag='negative' if r['split']=='negative' else 'final-B' if k.startswith('B-') else 'final-A',owner='final',exact=r['split']!='negative',split=r['split'],eventful=True)for k,r in cases.items()];a['waves']=[4,5,6];a['paired']=96
 for i in range(192):
  r=dict(lesson_id=str(i//2),target=17 if i%2==0 else 50256,position=i%2,scored=True,w_before='x',w_after='y');a['writer'].append(dict(r,w_applied=.01));a['live'].append(dict(r,applied_native_norm=.01))
 a['authority']=[dict(key=k,eligible=[0],selected=[0],apical=[dict(row=0,trace_status='unique')])for k,r in cases.items()if r['split']!='negative']
 a['teacher']=[dict(key=k,split='heldout',reference='Jane',owner_after='final',actual=dict(available=True,token_count=1,token_rank_trace=[dict(candidate_count=50257,position=0,gold_token_id=17)],termination=dict(position=1,target_token=50256,available=True)))for k,r in cases.items()if r['split']=='heldout'and not k.startswith('B-')]
 a['delta']=dict(W_A='W_A',W_B='a'*64,delta_norm=.1,protected_span_score_change_norm=.001);a['term']=dict(status='COMPLETE',clock=1920,final_owner='final',A_exact=24,B_exact=24);a['restore']=dict(owner='initial',bank='bank',sidecar='sidecar',clock=960)
 return cases,a,anchor,aq

class StrictAudit(unittest.TestCase):
 def test_complete_inventory_and_real_held_teacher_count(self):
  c,a,n,q=complete_fixture();self.assertTrue(teacher_inventory(c,a['teacher'],[]));self.assertEqual(complete_arm(a,c,n,q),(True,[]))
 def test_partial_or_duplicate_does_not_promote(self):
  c,a,n,q=complete_fixture()
  for field,transform in [('teacher',lambda x:x[:-1]),('panels',lambda x:x[:-1]),('panels',lambda x:x[:-1]+x[:1]),('authority',lambda x:x[:-1]),('delta',lambda x:None),('term',lambda x:None),('restore',lambda x:None),('writer',lambda x:x[:-1])]:
   b=copy.deepcopy(a);b[field]=transform(b[field]);ok,missing=complete_arm(b,c,n,q);self.assertFalse(ok);self.assertTrue(missing)
  b=copy.deepcopy(a);b['teacher'][0]['actual']['token_rank_trace'][0]['gold_token_id']=42;self.assertFalse(complete_arm(b,c,n,q)[0]);b=copy.deepcopy(a);b['authority'][0]['selected']=[999];self.assertFalse(complete_arm(b,c,n,q)[0]);b=copy.deepcopy(a);b['writer'][0]['w_after']='bad';self.assertFalse(complete_arm(b,c,n,q)[0])
 def test_archive_sha_and_no_partial_interior_line(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);raw=b'{"stage":"one"}\n{"stage":"two"}\n';part=p/'part.gz';part.write_bytes(gzip.compress(raw));h=lambda b:hashlib.sha256(b).hexdigest();idx=p/'index.json';obj=dict(raw_bytes=len(raw),raw_sha256=h(raw),lines=2,parts=[dict(file='part.gz',bytes=part.stat().st_size,sha256=h(part.read_bytes()),raw_bytes=len(raw),lines=2)]);idx.write_text(json.dumps(obj));self.assertEqual([x['stage']for x in archive(idx)],['one','two','_archive_integrity']);obj['raw_sha256']='0'*64;idx.write_text(json.dumps(obj))
   with self.assertRaises(ValueError):list(archive(idx))
if __name__=='__main__':unittest.main(verbosity=2)

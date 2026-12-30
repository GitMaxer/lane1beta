import copy,unittest
from audit_cache_v12d import *
def fixture():
 raw=np.zeros(64,dtype='<f4').tobytes();q=dict(shape=[64],dtype='float32',sha=sha(raw),b64=base64.b64encode(raw).decode(),device='cpu');key={k:v for k,v in q.items()if k!='device'};key['dtype']='torch.float32'
 stamps=[[n,i,0,[0,64]if i==0 else [0],'torch.float32',0]for i,n in enumerate(DEPS)]
 deps={n:dict(shape=x[3],dtype=x[4],content_sha='a'*64)for n,x in zip(DEPS,stamps)}
 dep=dict(raw_memory_stamp=stamps,dependencies=deps,content_sha=native_sha(deps),threshold=.985)
 ret=dict(query=key,pole_idx=None,resonance=0.,trace=[],trace_status='no_poles')
 def proof(payload,stamp,yes):
  return dict(flags={k:yes for k in FLAGS},hit_expected=yes,cache_payload=payload,cache_raw_sha=cache_raw(payload,stamp),historical_memory_stamp=stamp,dependency_content_sha=dep['content_sha'],live_memory_stamp=dep['raw_memory_stamp'],threshold=dep['threshold'],owner_pid=1,native_feedback_enabled=True)
 b=proof(None,None,False);a=proof(ret,stamps,True)
 return dict(stage='apical_cache_call',fixture=False,call=1,query=q,dependencies=dep,before=b,after=a,actual_resolve_calls=1,actual_resolve_results=[[None,0.]],returned_payload=ret,returned_semantic_sha=sha(canon(ret)),output_authority=False)
class Tests(unittest.TestCase):
 def test_miss_and_exact_hit(self):
  r=fixture();s=copy.deepcopy(r);s['call']=2;s['before']=copy.deepcopy(r['after']);s['actual_resolve_calls']=0;s['actual_resolve_results']=[]
  z=call_sequence([r,s]);self.assertEqual((z['calls'],z['hits'],z['recomputes']),(2,1,1))
 def test_raw_stamp_not_normalized(self):
  r=fixture();p=r['returned_payload'];s=r['dependencies']['raw_memory_stamp'];t=copy.deepcopy(s);t[5][5]=5
  self.assertNotEqual(cache_raw(p,s),cache_raw(p,t));self.assertNotEqual(exported_cache_merkle(cache_obj(p,s)),exported_cache_merkle(cache_obj(p,t)))
 def test_raw_digest_and_hit_predicate(self):
  r=fixture();r['before']['hit_expected']=True
  with self.assertRaises(RuntimeError):cache_call(r)
  r=fixture();r['after']['cache_raw_sha']='0'*64
  with self.assertRaises(RuntimeError):cache_call(r)
 def test_clear_requires_no_claim(self):
  r=fixture();p=r['after'];x=dict(raw_cache_before=p['cache_raw_sha'],raw_cache_after=native_sha(None),historical_payload=p['cache_payload'],removed_live_owner_proof=True,exact_dependency_content_unchanged=True,raw_state_equality_claim=False)
  invalidation(x,p);x['raw_state_equality_claim']=True
  with self.assertRaises(RuntimeError):invalidation(x,p)
 def test_only_exact_known_metadata_slots(self):
  a=dict(kind='int',value=1);b=dict(kind='int',value=2)
  p=['core','_apical_episode_cache','memory_stamp','items',5,'items',5];r=classify(dict(non_timestamp_differences=[dict(path=p,a=a,b=b)]));self.assertTrue(r['only_reviewed_apical_stamp_slots']);self.assertFalse(r['raw_parity_waived'])
  r=classify(dict(non_timestamp_differences=[dict(path=['core','_apical_episode_cache','pole_idx'],a=a,b=b)]));self.assertFalse(r['only_reviewed_apical_stamp_slots'])
if __name__=='__main__':unittest.main()

import dataclasses,hashlib,unittest
import numpy as np
import full_utility as v1
from rectangular import RectInput,choose

def sh(s):return hashlib.sha256(s.encode()).hexdigest()
def world(seed=42,n=12,v=257,prior=(0,1),quota=2):
 rng=np.random.default_rng(seed);contexts=tuple(i//(n//3)for i in range(n));probe=tuple(f's{i:02}'for i in range(n));inds=[i for i,c in enumerate(contexts)if c in prior];cand=tuple(probe[i]for i in inds);m=len(cand);known=tuple(range(8));y=rng.integers(0,7,n,dtype=np.int64);pt=np.column_stack([y[inds],np.full(m,7,np.int64)]);S=rng.normal(size=(n,v))*.1;C=rng.normal(size=(m,2,n));G=np.ascontiguousarray(rng.uniform(0,.3,(m,2)));z=rng.normal(size=(m,2,v));e=np.exp(z-z.max(axis=-1,keepdims=True));E=-e/e.sum(axis=-1,keepdims=True)
 for j in range(m):
  for p in (0,1):E[j,p,pt[j,p]]+=1.
 missing=tuple(s for s in probe if s not in cand)[::2]
 return RectInput(probe,cand,tuple(range(v)),y,np.ascontiguousarray(S),np.ascontiguousarray(C),G,np.ascontiguousarray(E),np.ascontiguousarray(pt),contexts,known,missing,tuple(sh(s)for s in probe),tuple(sh('candidate:'+s)for s in cand),'synthetic_oracle','0'*64)
class Tests(unittest.TestCase):
 def test_exact_rectangular_oracle_all_probes(self):
  for seed in range(4):
   x=world(seed);a=choose(x,prior=(0,1),quota=2,dose=4,top_k=4);b=choose(x,prior=(0,1),quota=2,dose=4,method='dense')
   for k in ('chosen','receipts','before','after','objective'):self.assertEqual(a[k],b[k])
   self.assertEqual(len(a['before']),12);self.assertEqual(a['eligible_candidate_count'],8);self.assertTrue(set(a['chosen']).isdisjoint(x.missing_STOP));self.assertFalse(a['authority']or a['execution_permitted'])
 def test_reject_fabricated_missing_STOP_or_dropped_probe(self):
  x=world()
  bad=(dataclasses.replace(x,missing_STOP=(x.candidate_sources[0],)),dataclasses.replace(x,coefficients=x.coefficients[:,:,:-1].copy()),dataclasses.replace(x,errors=x.errors[:-1].copy()),dataclasses.replace(x,probe_receipt_shas=x.probe_receipt_shas[:-1]),dataclasses.replace(x,phase_targets=x.phase_targets[:,::-1].copy()))
  for q in bad:
   with self.assertRaises(ValueError):choose(q,prior=(0,1),quota=2,dose=4)
  with self.assertRaises(ValueError):choose(x,prior=(0,1,2),quota=4,dose=12)
 def test_new_probe_without_STOP_can_change_selection(self):
  # Two eligible sources in each old context, one vulnerable new probe. Candidate 0 helps own margin but harms new; candidate1 mildly helps own and no new harm.
  n=5;v=4;probe=('a0','a1','b0','b1','new');cand=probe[:4];y=np.zeros(n,np.int64);S=np.zeros((n,v),np.float64);S[:,0]=.1;C=np.zeros((4,2,n),np.float64);G=np.ones((4,2),np.float64);E=np.zeros((4,2,v),np.float64);E[:,0,0]=1;E[:,0,1]=-1;E[:,1,3]=1;E[:,1,2]=-1;pt=np.column_stack([np.zeros(4,np.int64),np.full(4,3,np.int64)])
  C[0,0,0]=1.;C[0,0,4]=-1.;C[1,0,1]=.5;C[2,0,2]=.2;C[3,0,3]=.1
  x=RectInput(probe,cand,tuple(range(v)),y,S,C,G,E,pt,(0,0,1,1,2),(0,1,3),('new',),tuple(sh(s)for s in probe),tuple(sh(s)for s in cand),'synthetic_oracle','1'*64)
  full=choose(x,prior=(0,1),quota=1,dose=2,top_k=2);self.assertEqual(full['chosen'][0],'a1');self.assertEqual(len(full['before']),5)
  # Explicitly incorrect diagnostic excluding vulnerable new source, not a policy.
  omit=dataclasses.replace(x,probe_sources=probe[:4],y=y[:4].copy(),baseline=S[:4].copy(),coefficients=C[:,:,:4].copy(),probe_contexts=(0,0,1,1),missing_STOP=(),probe_receipt_shas=x.probe_receipt_shas[:4]);bad=choose(omit,prior=(0,1),quota=1,dose=2,top_k=2);self.assertEqual(bad['chosen'][0],'a0')
 def test_v1_equivalence_eligible_sources_only(self):
  x=world();n=len(x.probe_sources);v=x.baseline.shape[1];m=len(x.candidate_sources);C=np.zeros((n,2,n),np.float64);G=np.ones((n,2),np.float64);E=np.zeros((n,2,v),np.float64);pt=np.column_stack([x.y,np.full(n,7,np.int64)]);C[:m]=x.coefficients;G[:m]=x.gains;E[:m]=x.errors;pt[:m]=x.phase_targets
  # Mathematical synthetic-only comparison; v1's unused nonprior zero array is
  # not actual missing STOP evidence. v2 has no such rows by construction.
  q=v1.Input(x.probe_sources,x.token_ids,x.y,x.baseline,C,G,E,pt,x.probe_contexts,x.known_cols,'synthetic_oracle',x.probe_receipt_shas,x.projector_sha)
  a=v1.choose(q,quota=2,top_k=8);b=choose(x,prior=(0,1),quota=2,dose=4,top_k=8)
  for k in ('chosen','receipts','before','after','objective'):self.assertEqual(a[k],b[k])
if __name__=='__main__':unittest.main()

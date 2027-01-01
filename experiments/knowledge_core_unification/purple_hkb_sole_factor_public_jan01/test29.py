import unittest,json
from experiments.knowledge_core_unification.hkb.superposition import _probe
from source29 import *
from carrier29 import *
from public29 import *
from search27 import panel
from fixture27 import target_key
from bench29 import theta,reachable_numeric,sem
class Tests(unittest.TestCase):
 def make(self,mode,seed=79101,shape=(256,3,2,12)):
  w=build(seed,mode,shape);a=CarrierAdapter(w,theta());p=FactorPublic(a);q={x['kind']:FactorCue.from_panel(x,w['width']) for x in panel(w)};return w,a,p,q
 def test_cross_authority_current_read_not_cast(self):
  arms=[self.make(m) for m in MODES];frames=[p.propose_factor(q['old']) for w,a,p,q in arms]
  for i,(w,a,p,q) in enumerate(arms):
   f=frames[i];self.assertEqual(f.status,'candidate_only');self.assertEqual(sem(f),sem(frames[0]));self.assertFalse(f.source_authority);self.assertFalse(f.execution_permitted);self.assertIsNotNone(f.source_read);self.assertFalse(f.source_read['proposal_authority'])
   self.assertTrue(p.verify_factor(f,q['old']))
   if i:self.assertFalse(p.verify_factor(frames[0],q['old']))
   self.assertEqual(reachable_numeric(w['body'].gate),{'raw':1,'compact':0} if i==0 else {'raw':0,'compact':1})
   mf=p.propose_factor(q['missing_mix']);self.assertEqual(mf.status,'unobserved_product');self.assertIsNone(mf.source_read)
  self.assertEqual(arms[2][1].state,arms[3][1].state);self.assertFalse(arms[3][2].verify_factor(frames[2],arms[3][3]['old']))
 def test_actual_hard_cap_pending_and_external_reissue_all_sole(self):
  for mode in ('flat','compact','persistent'):
   w,a,p,q=self.make(mode);old=p.propose_factor(q['missing_mix']);g=w['body'].gate;generous=g.combined_budget;g.combined_budget=g.allocation()['combined'];_,ops=next(mutations(w))
   # External source owner commits once, derived view only observes/synchronizes.
   change=w['body'].write(ops);self.assertEqual(change.status,'source_committed_memory_pending')
   n=len(w['body'].owner._journal);x=p.sync_after_external();self.assertEqual(x['status'],'pending_memory');self.assertEqual(n,len(w['body'].owner._journal))
   f=p.propose_factor(q['missing_mix']);self.assertEqual(f.status,'pending_memory');self.assertIsNone(f.candidate);self.assertIsNone(f.source_read);self.assertFalse(p.verify_factor(old,q['missing_mix']))
   c,r,o=w['future']['combo'];packet=_probe(target_key(w['tag'],c,r,o)).wire();read=p.read(packet);self.assertEqual(read.factual['status'],'observed');self.assertEqual(read.geometry['status'],'pending_memory');self.assertIsNone(read.generation);self.assertTrue(p.verify_read(read,packet));self.assertFalse(p.verify_factor(read,q['missing_mix']))
   ch=w['body'].resume(budget=generous);self.assertEqual(ch.status,'source_and_memory_current');sync=p.sync_after_external();self.assertEqual(sync['status'],'current');self.assertFalse(sync['source_replayed']);self.assertEqual(n,len(w['body'].owner._journal))
   self.assertEqual(p.propose_factor(q['missing_mix']).candidate,w['missing']);self.assertEqual(p.sync_after_external()['status'],'already_current');self.assertEqual(n,len(w['body'].owner._journal))
 def test_actual_external_CAS_missed_transition_requires_rebuild(self):
  w,a,p,q=self.make('persistent');it=mutations(w);epoch=w['body']._state()[0];n=len(w['body'].owner._journal)
  _,ops=next(it);ch=w['body'].write(ops);self.assertEqual(ch.status,'source_and_memory_current');s=p.sync_after_external();self.assertEqual(s['status'],'current');self.assertEqual(len(w['body'].owner._journal),n+len(ops));self.assertEqual(p.sync_after_external()['status'],'already_current')
  _,op2=next(it);w['body'].write(op2);_,op3=next(it);w['body'].write(op3)
  n=len(w['body'].owner._journal);st=w['body']._state();s=p.sync_after_external();self.assertEqual(s['status'],'rebuild_required');self.assertTrue(p.retired);self.assertEqual(len(w['body'].owner._journal),n)
  self.assertEqual(p.propose_factor(q['new_role']).status,'rebuild_required')
  rebuilt=p.rebuild_factor_view();self.assertIs(rebuilt.body,w['body']);self.assertEqual(rebuilt.a.state,st);self.assertEqual(len(w['body'].owner._journal),n);self.assertEqual(rebuilt.propose_factor(q['new_role']).candidate,w['future']['role'])
 def test_weak_best_and_distant_current_all_sole(self):
  for mode in ('compact','persistent'):
   w,a,p,q=self.make(mode);distant=a.routes[w['distant']].wire()
   for phase,ops in mutations(w):
    a.update(ops);self.assertEqual(a.routes[w['distant']].wire(),distant);self.assertEqual(p.propose_factor(q['distant']).candidate,w['distant'])
    if phase=='weak_competitor':f=p.propose_factor(q['old_revised']);self.assertEqual(f.status,'unqualified_product');self.assertIsNone(f.source_read)
    if phase=='revoke_competitor':self.assertEqual(p.propose_factor(q['old_revised']).candidate,w['chosen']);break
 def test_source_only_ABA_and_numeric_reuse(self):
  w,a,p,q=self.make('persistent',shape=(512,3,2,12));prior=None
  for phase,ops in mutations(w):
   if phase=='same_cas_aba':prior=p.propose_factor(q['distant']);st=a.state;A=a.A;O=a.O
   d=a.update(ops)
  self.assertEqual(a.state[1:],st[1:]);self.assertGreater(a.state[0],st[0]);self.assertIs(a.A,A);self.assertIs(a.O,O);self.assertFalse(p.verify_factor(prior,q['distant']));self.assertEqual(p.propose_factor(q['distant']).candidate,w['distant'])
 def test_typed_factor_cue_and_tampered_prior_view(self):
  w,a,p,q=self.make('persistent');other=CarrierAdapter(w,theta());pub=FactorPublic(other)
  with self.assertRaises(ValueError):FactorCue(256,q['old'].bound,q['old'].markers,q['old'].content,version='foreign')
  with self.assertRaises(ValueError):p.propose_factor(dict())
  # Alter previous capability reference; externally commit source once.
  other.records=MappingProxyType(dict(other.records));_,ops=next(mutations(w));w['body'].write(ops);n=len(w['body'].owner._journal)
  self.assertEqual(pub.sync_after_external()['status'],'rebuild_required');self.assertEqual(len(w['body'].owner._journal),n)
  self.assertEqual(pub.propose_factor(q['missing_mix']).status,'rebuild_required')
 def test_optimized_public_source_lane_reference_parity(self):
  from search27 import adjudicate
  for mode in ('raw','flat','compact','persistent'):
   w,a,p,qs=self.make(mode)
   for k in ('old','missing_mix','alias_no_bound','unknown'):
    cue=qs[k];z=prepare(a,cue);reference=adjudicate(z,cue.internal(),dense(z));f=p.propose_factor(cue)
    self.assertEqual((f.status,f.winning_product,f.candidate),(reference['status'],reference['winning_product'],reference['candidate']))
    if f.candidate is not None:
     proof,status,actual=a.resolve_route(f.candidate,cue.content);self.assertEqual(status,'candidate_only');self.assertEqual(json.loads(actual.wire()),f.source_read)
    else:self.assertIsNone(f.source_read)
 def test_same_state_tampered_sync_retires(self):
  w,a,p,qs=self.make('persistent');a.records=MappingProxyType(dict(a.records));n=len(w['body'].owner._journal)
  self.assertEqual(p.sync_after_external()['status'],'rebuild_required');self.assertEqual(len(w['body'].owner._journal),n);self.assertEqual(p.propose_factor(qs['old']).status,'rebuild_required')
 def test_public_bounded_exact_rowstripe_cross_solver(self):
  for mode in MODES:
   w,a,p,qs=self.make(mode);stripepub=FactorPublic(a,'rowstripe',8)
   for k in ('old','missing_mix','mixed_existing','alias_no_bound','unknown'):
    f=p.propose_factor(qs[k]);g=stripepub.propose_factor(qs[k]);self.assertEqual(f.wire(),g.wire());self.assertTrue(p.verify_factor(g,qs[k]));self.assertTrue(stripepub.verify_factor(f,qs[k]))
if __name__=='__main__':unittest.main()

import os,unittest
from contextlib import contextmanager
import panel as rp
from test_real_source_bank_scope import RealSourceBank
from native_source_synaptic_bank import NativeSourceSynapticBank,digest
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
from native_private_dependencies import requalify
from ziwago.cortex.spiking_language import without_prediction_credit
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualHistoricalDependency(unittest.TestCase):
 def make(self,transition_only=False,dependency_leases=False):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();q2=b.declared['train-1-1-giver-0']
    if transition_only:l.w_projector[:128].zero_();l.w_projector[384:].zero_()
    occ=list(b.query_registry._occ.values());a=next(z for z in occ if z.source_id==q2.source_id and z.role==q2.cue.role);v=next(z for z in occ if z.source_id==q2.source_id and z.role=='context')
    b.query[q2.source_id]=(a,v);router=NativeSourceSynapticBank(c,b,q.cue.literal,strict_dependencies=True,dependency_leases=dependency_leases)
    for source,aa,bb in ((q,cue,ctx),(q2,a,v)):
      s,p,chosen=helper.selected(c,b,source,aa,bb)
      try:
        with router.scope():
          with CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(source.source_id,writing=True)as call:
            s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
            l.predict(out,l.token_ids);self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
      finally:s.close()
    self.assertEqual(len(router.dependencies),2);self.assertEqual(router.dependency_commits,router.bank.commits)
    return helper,c,l,b,q,cue,ctx,q2,a,v,router
 def attempt(self,x,should_refuse):
    helper,c,l,b,q,cue,ctx,q2,a,v,r=x;s,p,chosen=helper.selected(c,b,q2,a,v);tick=c.chemistry.tick;before=digest(r.bank);root=t_sha(l.w_projector)
    try:
      with r.scope():
       if should_refuse:
        with self.assertRaises((ValueError,RuntimeError)):
          with b.scope(q2.source_id)as call:
            s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;c._prepare_language_sequence(chosen)
       else:
        with b.scope(q2.source_id)as call:
          s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
          with without_prediction_credit(l):l.predict(out,l.token_ids)
      if should_refuse:self.assertEqual(c.chemistry.tick,tick)
      else:self.assertGreater(c.chemistry.tick,tick)
      self.assertEqual(digest(r.bank),before);self.assertEqual(t_sha(l.w_projector),root)
    finally:s.close()
 def test_historical_query_and_unrelated(self):
    x=self.make();helper,c,l,b,q,cue,ctx,q2,a,v,r=x
    try:
      other=next(z for z in b.query_registry._occ.values()if z.source_id not in r.dependencies);b.query_registry.revoke(other.occurrence_id)
      self.attempt(x,False);old_deps=dict(r.dependencies);r.dependencies.pop(q.source_id);self.attempt(x,True);r.dependencies=old_deps
      self.attempt(x,False);b.query_registry.revoke(cue.occurrence_id);self.assertTrue(requalify(b,r.dependencies[q2.source_id]));self.assertFalse(requalify(b,r.dependencies[q.source_id]));self.attempt(x,True)
    finally:r.close();b.fact_registry.close()
 def test_historical_fact_revocation(self):
    x=self.make();helper,c,l,b,q,cue,ctx,q2,a,v,r=x
    try:
      f=next(f for f in rp.observed_facts()if f.context.literal==q.context.literal and getattr(f,q.cue.role).literal==q.cue.literal)
      occ=next(z for z in b.fact_registry.sources._occ.values()if z.source_id==f.source_id and z.role=='giver');b.fact_registry.sources.revoke(occ.occurrence_id)
      self.assertTrue(requalify(b,r.dependencies[q2.source_id]));self.assertFalse(requalify(b,r.dependencies[q.source_id]));self.attempt(x,True)
    finally:r.close();b.fact_registry.close()

 def test_dependency_transaction_post_publish_failure(self):
    x=self.make();helper,c,l,b,q,cue,ctx,q2,a,v,r=x
    before=digest(r.bank);commits=r.bank.commits;deps=dict(r.dependencies);pin0=r.dependency_pin;old_scope=b.scope
    @contextmanager
    def failed(sid,**kw):
      with old_scope(sid,**kw)as call:yield call
      raise RuntimeError('injected outer source publication failure')
    b.scope=failed;s,p,chosen=helper.selected(c,b,q2,a,v)
    try:
      with self.assertRaises(RuntimeError):
       with r.scope():
        with CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q2.source_id,writing=True)as call:
          s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
          l.predict(out,l.token_ids);self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
      self.assertEqual(digest(r.bank),before);self.assertEqual(r.bank.commits,commits);self.assertEqual(r.dependencies,deps);self.assertEqual(r.dependency_pin,pin0)
    finally:s.close();b.scope=old_scope;r.close();b.fact_registry.close()

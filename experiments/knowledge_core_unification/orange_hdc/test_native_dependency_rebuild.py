import os,unittest
from test_native_private_dependencies import ActualHistoricalDependency
from native_source_synaptic_bank import NativeSourceSynapticBank,digest
from native_private_dependencies import requalify
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualDependencyRebuild(unittest.TestCase):
 def test_rebuild_current_only_real_native_teacher(self):
    h=ActualHistoricalDependency();x=h.make(True);helper,c,l,b,q,cue,ctx,q2,a,v,old=x;base=l.w_projector;root=t_sha(base);old_digest=digest(old.bank);new=None
    try:
      b.query_registry.revoke(cue.occurrence_id);self.assertFalse(requalify(b,old.dependencies[q.source_id]));self.assertTrue(requalify(b,old.dependencies[q2.source_id]))
      h.attempt(x,True);old.close()
      with self.assertRaises((ValueError,RuntimeError)):digest(old.bank)
      new=NativeSourceSynapticBank(c,b,q.cue.literal,strict_dependencies=True);self.assertEqual(new.bank.commits,0);self.assertEqual(len(new.dependencies),0)
      s,p,chosen=helper.selected(c,b,q2,a,v);tick=c.chemistry.tick
      try:
        with new.scope(),CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q2.source_id,writing=True)as call:
          s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
          l.predict(out,l.token_ids);self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
      finally:s.close()
      self.assertGreater(c.chemistry.tick,tick);self.assertEqual(new.bank.commits,1);self.assertEqual(set(new.dependencies),{q2.source_id});self.assertTrue(requalify(b,new.dependencies[q2.source_id]));self.assertNotEqual(digest(new.bank),old_digest)
      self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root)
      h.attempt((*x[:-1],new),False)
      self.assertEqual(t_sha(base),root)
    finally:
      if new is not None:new.close()
      if not old.bank.closed:old.close()
      b.fact_registry.close()

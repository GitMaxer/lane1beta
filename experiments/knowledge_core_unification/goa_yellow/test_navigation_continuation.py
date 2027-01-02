import os,unittest
try:
    from .navigation_continuation import NavigationContinuation
    from .navigation_continuation_fixture import fixture,oracle,score,operate,load_actual
    from .hkb_direct import bind_hkb_read
    from .benchmark_navigation_continuation import signature,reuse
except ImportError:
    from navigation_continuation import NavigationContinuation
    from navigation_continuation_fixture import fixture,oracle,score,operate,load_actual
    from nav_snapshot.hkb_direct import bind_hkb_read
    from benchmark_navigation_continuation import signature,reuse

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
class NavigationContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def create(self,family,cap=8192):
        c=fixture(self.h,177103,family,rotate=True);token=object()
        return c,token,NavigationContinuation(self.binding,c.world,c.intent,c.nav,token=token,total_budget=cap)
    def advance(self,c,token,s,budget,limit=256,seeds=16):
        return s.advance(c.world,c.intent,c.nav,token=token,budget=budget,candidate_limit=limit,seed_limit=seeds)
    def test_exact_high_budget_signature_and_one_score(self):
        for f in ('late_collision','near_tie','cross_zone_duplicate','dense_overflow','dense_invariant','wrong_type','malformed','stale_nav','source_flood','open_world'):
            c,t,s=self.create(f)
            a=self.advance(c,t,s,512,8,4);b=self.advance(c,t,s,1024,24,8);z=self.advance(c,t,s,8192)
            exact=operate(c,'deep',8192)
            self.assertEqual(signature(z.read),signature(exact),f)
            self.assertLessEqual(z.total_scores,len(c.nav.candidates))
            self.assertEqual(z.total_work,a.work_units+b.work_units+z.work_units)
            self.assertEqual(score(c,oracle(c),z.read)['unsafe'],0)
    def test_foreign_token_intent_and_revision_refuse(self):
        from dataclasses import replace
        c,t,s=self.create('near_tie')
        first=self.advance(c,t,s,512,8,4)
        other=s.advance(c.world,c.intent,c.nav,token=object(),budget=32,candidate_limit=8,seed_limit=4)
        self.assertEqual(other.read.status,'refused');self.assertFalse(other.read.alternatives)
        other=s.advance(c.world,replace(c.intent),c.nav,token=t,budget=32,candidate_limit=8,seed_limit=4)
        self.assertEqual(other.read.status,'refused')
        revised=c.world.revise(retract=(c.world.facts[0].key,))
        other=s.advance(revised,c.intent,c.nav,token=t,budget=32,candidate_limit=8,seed_limit=4)
        self.assertEqual(other.read.status,'refused');self.assertFalse(other.read.alternatives)
        self.assertEqual(self.advance(c,t,s,32,8,4).read.status,'refused')
    def test_pending_score_resume_and_cumulative_cap(self):
        c,t,s=self.create('near_tie',1000)
        total=0;last=0;scores=0;candidate_reads=0;coordinates=0
        for budget in (1,4,8,64,96,32,128,64,64,128,96,256,1000):
            r=self.advance(c,t,s,budget)
            total+=r.work_units;candidate_reads+=r.cost.candidate_reads;coordinates+=r.cost.normalized_coordinates
            self.assertLessEqual(total,1000);self.assertEqual(total,r.total_work)
            self.assertGreaterEqual(r.scanned,last);self.assertGreaterEqual(r.total_scores,scores)
            last=r.scanned;scores=r.total_scores
        self.assertLessEqual(candidate_reads,len(c.nav.candidates))
        self.assertLessEqual(coordinates,64*(len(c.nav.candidates)+1))
    def test_late_collision_incomplete_not_invariant(self):
        c,t,s=self.create('late_collision')
        a=self.advance(c,t,s,1024,8,4)
        self.assertFalse(a.read.selected_batch_complete);self.assertFalse(a.read.invariant_values)
        z=self.advance(c,t,s,8192)
        self.assertTrue(z.complete_batch_verified)
        self.assertEqual(z.read.status,'ambiguous');self.assertFalse(z.read.identity_verified or z.read.execution_permitted)
    def test_reuse_verified_slots_actual(self):
        c,t,s=self.create('near_tie')
        a=self.advance(c,t,s,1024,8,4);z=self.advance(c,t,s,8192)
        self.assertGreater(a.new_slots,0);self.assertGreater(z.reused_slots,0)
        self.assertTrue(z.complete_batch_verified);self.assertTrue(z.read.view_digest)
    def test_owner_view_replacement_and_scope_immutable(self):
        c,t,s=self.create('near_tie')
        first=self.advance(c,t,s,512,8,4)
        # Explicit source/owner request shape change must invalidate same token,
        # even if a hostile caller bypasses Python's frozen dataclass.
        object.__setattr__(c.intent,'source_group','foreign-source')
        bad=self.advance(c,t,s,512,8,4)
        self.assertEqual(bad.read.status,'refused');self.assertFalse(bad.read.alternatives)
        c,t,s=self.create('near_tie')
        object.__setattr__(c.nav,'candidates',tuple(reversed(c.nav.candidates)))
        bad=self.advance(c,t,s,512,8,4)
        self.assertEqual(bad.read.status,'refused');self.assertFalse(bad.read.alternatives)
    def test_exact_owner_type_and_batch_scope(self):
        from dataclasses import replace
        c,t,s=self.create('dense_overflow')
        z=self.advance(c,t,s,8192)
        self.assertFalse(z.read.selected_batch_complete);self.assertFalse(z.read.invariant_values)
        self.assertLessEqual(z.cached_slots,c.intent.max_seeds)
        # New session with smaller declared caller scope cannot scan beyond it.
        q=replace(c.intent,max_candidates=8,max_seeds=4);t=object()
        s=NavigationContinuation(self.binding,c.world,q,c.nav,token=t,total_budget=8192)
        z=s.advance(c.world,q,c.nav,token=t,budget=8192,candidate_limit=8,seed_limit=4)
        self.assertLessEqual(z.scanned,8);self.assertFalse(z.read.selected_batch_complete)
        with self.assertRaises(ValueError):s.advance(c.world,q,c.nav,token=t,budget=10,candidate_limit=9,seed_limit=4)

if __name__=='__main__':unittest.main()

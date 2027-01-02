import os
import unittest
from dataclasses import replace
from pathlib import Path
from .benchmark_path_extraction import load_core,make_fixture,proof_class
from .path_read import read_path
from .revision_refresh import refresh_revision

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestRevisionRefresh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(Path(os.environ['GOA_HKB_CORE_PATH']))
    def setUp(self):
        self.w,self.l,self.q,self.p=make_fixture(self.h,'homogeneous',39017)
        self.prior=read_path(self.w,owner=self.p.owner,context=self.p.context,query=self.q,laws=self.l,budget=4096,audit_laws=True)
        self.assertTrue(self.prior.independent_plan)
    def call(self,new,laws=None,prior=None,cap=4096):
        return refresh_revision(new,self.prior if prior is None else prior,owner=self.p.owner,context=self.p.context,query=self.q,previous_laws=self.l,current_laws=self.l if laws is None else laws,budget=cap)
    def changed(self,scope,f):
        return self.w.revise(add=(self.h.Fact('fresh',scope,f.subject,f.role,f.obj,'fresh-observer'),))
    def test_other_scope_fresh_current_pins(self):
        new=self.changed('unrelated-new',self.w.facts[0]);r=self.call(new)
        fresh=read_path(new,owner=self.p.owner,context=self.p.context,query=self.q,laws=self.l,budget=4096,audit_laws=True)
        self.assertEqual(proof_class(r.result),proof_class(fresh.result))
        self.assertEqual(r.status,'derived');self.assertTrue(r.verified.independently_closed)
        self.assertNotEqual(r.prior_generation,r.current_generation)
        self.assertTrue(all(e.version==new.version for e in r.plan.view.edges))
        self.assertFalse(r.execution_permitted)
        for cap in range(0,r.work_units):
            x=self.call(new,cap=cap);self.assertLessEqual(x.work_units,cap)
            if x.result and x.result.status=='derived':self.assertEqual(proof_class(x.result),proof_class(fresh.result))
    def test_current_scope_stale_law_and_explicit_repin(self):
        visited={(s.subject,s.predicate) for s in self.prior.plan.view.slots}
        f=next(f for f in self.w.facts if f.scope==self.p.context and (f.subject,f.role) not in visited)
        new=self.changed(self.p.context,f)
        r=self.call(new);self.assertEqual(r.reason,'stale_current_law');self.assertIsNone(r.result)
        # Fixture supplies explicit fresh law evaluation pins; GOA does not
        # infer this permission from the fact that queried slots are unchanged.
        new_laws=tuple(replace(l,fit_versions=((self.p.context,new.scope_versions[self.p.context]),)) for l in self.l)
        r=self.call(new,new_laws);self.assertEqual(r.status,'derived');self.assertTrue(r.verified.independently_closed)
    def test_touched_slot_and_forged_hint_refuse(self):
        source=self.prior.plan.view.edges[0].id;f=self.w.records[source]
        new=self.changed(self.p.context,f)
        new_laws=tuple(replace(l,fit_versions=((self.p.context,new.scope_versions[self.p.context]),)) for l in self.l)
        r=self.call(new,new_laws);self.assertEqual(r.reason,'slot_changed');self.assertIsNone(r.result)
        v=self.prior.plan.view;slot=next(s for s in v.slots if s.edge_ids);ids=set(slot.edge_ids)
        fake=replace(self.prior,plan=replace(self.prior.plan,view=replace(v,edges=tuple(e for e in v.edges if e.id not in ids),slots=tuple(s for s in v.slots if s!=slot))))
        new=self.changed('unrelated-new',self.w.facts[0]);r=self.call(new,prior=fake)
        self.assertIsNone(r.result);self.assertTrue(r.reason.startswith('fresh_plan:'))

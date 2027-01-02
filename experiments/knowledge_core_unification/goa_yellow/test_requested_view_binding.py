"""Adversarial actual-valid foreign view injection at internal extraction boundary."""
import os,random,math,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from . import navigation_multirole as multi, context_comparison as ctx
from . import navigation_screen as screen, context_comparison_groups as groups
from .extraction import extract_view,verify_current_view,matches_direct_view_request
from .test_navigation_multirole import fixture as nav_fixture,single_intent
from .test_context_comparison import fixture as ctx_fixture,oracle_slot,oracle_pair

class TestRequestedBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def nav_world(self,k):
        w,i,n=nav_fixture(self.c,74231+k,4+k%3,2+k%3,16+k%8,('heterogeneous','uniform','ties','zones','plain')[k%5])
        x=w.revise(add=(self.c.Fact('foreign-row','foreign','s0','r0','v9','source-a'),))
        q=replace(i.request,generation=x.version,expected_scope_version=x.scope_versions['scope'])
        # Explicit duplicate candidate; same score, alternate zone; no extra subject.
        return x,replace(i,request=q),replace(n,generation=x.version,candidates=n.candidates+(n.candidates[0],))
    def foreign(self,w,req,budget,**kw):
        q=replace(req,context='foreign',expected_scope_version=w.scope_versions['foreign'])
        v=extract_view(w,q,budget,**kw)
        self.assertTrue(v.complete)
        self.assertTrue(verify_current_view(w,v,budget,owner=req.owner).ok)
        return v
    def test_valid_foreign_views_refused(self):
        for k in range(10):
            w,i,n=self.nav_world(k)
            for mod,method in ((multi,'union'),(multi,'per_role')):
                with patch.object(mod,'extract_view',self.foreign):
                    r=mod.read_multirole_navigation(self.b,w,i,n,budget=1000000,method=method)
                    self.assertFalse(r.role_reads or r.complete_all_roles);self.assertEqual(r.status,'refused')
            with patch.object(screen,'extract_view',self.foreign):
                r=screen.read_screened_navigation(self.b,w,single_intent(i,i.constraints[0]),n,budget=1000000,method='exact')
                self.assertFalse(r.read.alternatives);self.assertEqual(r.read.status,'refused')
    def test_valid_context_foreign_missing_refused(self):
        for k in range(10):
            w,i=ctx_fixture(self.c,84231+k,3+k%3,3,2+k%3,('heterogeneous','unequal','source_only','plain')[k%4])
            # Foreign scope contains only anchor, every requested named subject slot closed empty.
            x=w.revise(add=(self.c.Fact('foreign-anchor','foreign','anchor','r0','v0','anchor-source'),))
            i=replace(i,generation=x.version)
            for method in ('scope_union','scope_union_reserved','role_batch','per_slot'):
                with patch.object(ctx,'extract_view',self.foreign):
                    r=ctx.read_context_comparison(self.b,x,i,budget=1000000,method=method)
                    self.assertEqual(r.status,'refused');self.assertFalse(r.slots or r.comparisons)
                with patch.object(ctx,'extract_view',self.foreign):
                    r=groups.read_context_comparison_groups(self.b,x,i,budget=1000000,method=method,expand_all=True)
                    self.assertFalse(r.groups_independently_verified or r.expansion_complete or r.groups)
    def test_valid_self_declared_wrong_roles_seeds_scope_refused(self):
        w,i,n=self.nav_world(2)
        q=replace(i.request,cue=(),subjects=('s0','s1'),active_zones=())
        from .extraction import ExtractionBudget
        b=ExtractionBudget(max_work_units=10000)
        full=extract_view(w,q,b,owner=q.owner)
        self.assertTrue(matches_direct_view_request(full,q,q.expected_scope_version))
        for changed in (replace(q,roles=q.roles[:-1]),replace(q,subjects=q.subjects[:1]),
                        replace(q,subjects=q.subjects[::-1]),replace(q,depth=2),
                        replace(q,context='foreign',expected_scope_version=w.scope_versions['foreign'])):
            v=extract_view(w,changed,b,owner=q.owner)
            self.assertTrue(verify_current_view(w,v,b,owner=q.owner).ok)
            self.assertFalse(matches_direct_view_request(v,q,q.expected_scope_version))
    def test_actual_view_row_receipt_tampering_and_stale(self):
        from .extraction import ExtractionBudget
        for k in range(20):
            w,i,n=self.nav_world(k)
            q=replace(i.request,cue=(),subjects=('s0','s1'),active_zones=())
            b=ExtractionBudget(max_work_units=10000)
            full=extract_view(w,q,b,owner=q.owner)
            good=verify_current_view(w,full,b,owner=q.owner)
            self.assertTrue(good.ok)
            e=full.edges[0]
            idx=next(j for j,s in enumerate(full.slots) if e.id in s.edge_ids)
            slot=full.slots[idx]
            bad=(replace(full,edges=full.edges[1:]),
                 replace(full,edges=(replace(e,source='forged-source'),)+full.edges[1:]),
                 replace(full,edges=(replace(e,object='v15'),)+full.edges[1:]),
                 replace(full,edges=(replace(e,version='forged-generation'),)+full.edges[1:]),
                 replace(full,edges=(replace(e,context='foreign'),)+full.edges[1:]),
                 replace(full,edges=(e,)+full.edges),
                 replace(full,slots=full.slots[:idx]+(replace(slot,edge_ids=slot.edge_ids[1:]),)+full.slots[idx+1:]),
                 replace(full,slots=full.slots[:idx]+full.slots[idx+1:]))
            for tampered in bad:
                for cap in (0,1,good.work_units,10000):
                    v=verify_current_view(w,tampered,replace(b,max_work_units=cap),owner=q.owner)
                    self.assertFalse(v.ok);self.assertLessEqual(v.work_units,cap)
            # Same requested scope contents across unrelated revision still has
            # old global generation, so must refuse even though scope hash matches.
            x=w.revise(add=(self.c.Fact('foreign-extra','foreign','s0','r0','v8','source-b'),))
            self.assertEqual(x.scope_versions[q.context],w.scope_versions[q.context])
            self.assertFalse(verify_current_view(x,full,b,owner=q.owner).ok)
            self.assertFalse(verify_current_view(w,full,b,owner='foreign-owner').ok)
            for cap in (0,1,good.work_units-1,good.work_units):
                v=verify_current_view(w,full,replace(b,max_work_units=cap),owner=q.owner)
                self.assertLessEqual(v.work_units,cap)
                self.assertEqual(v.ok,cap==good.work_units)
    def test_generated_context_and_navigation_raw_oracle(self):
        for k in range(25):
            w,i=ctx_fixture(self.c,54231+k,3+k%4,2+k%4,2+k%4,('heterogeneous','unequal','source_only','missing_conflict','plain')[k%5])
            if k%4==0:
                x=w.revise(add=(self.c.Fact('later','context-0','anchor','r0','v9','new-source'),));i=replace(i,generation=x.version);w=x
            truth={(s.context,sub,c):oracle_slot(w,s,sub,c) for s in i.scopes for c in s.constraints for sub in i.subjects}
            for cap in (0,1,80,400,2000,1000000):
                r=groups.read_context_comparison_groups(self.b,w,i,budget=cap,expand_all=True)
                self.assertLessEqual(r.work_units,cap)
                for x in r.slots:
                    if x.qualified or x.status!='slot_unqualified':self.assertEqual(x,truth[x.context,x.subject,x.constraint])
                if r.expansion_complete:
                    actual={(x.context,x.subject,x.constraint):x for x in r.slots}
                    for block in r.expanded_blocks:
                        for p in block.pairs:
                            self.assertEqual(p,oracle_pair(actual[p.left_context,block.subject,block.constraint],actual[p.right_context,block.subject,block.constraint]))
                else:self.assertFalse(r.expanded_blocks)
            w,i,n=self.nav_world(k);q=i.request
            norm=math.hypot(*q.cue);u=tuple(x/norm for x in q.cue);best={}
            for c in n.candidates:
                if c.zone not in q.active_zones:continue
                norm=math.hypot(*c.vector);v=max(-1.,min(1.,math.fsum(a*(b/norm) for a,b in zip(u,c.vector))))
                if v<q.min_score:continue
                if c.subject not in best or (v,-c.zone)>best[c.subject]:best[c.subject]=(v,-c.zone)
            subjects=tuple(sorted(best,key=lambda s:(-best[s][0],s,-best[s][1])))
            for cap in (0,1,800,4000,12000,1000000):
                r=multi.read_multirole_navigation(self.b,w,i,n,budget=cap)
                self.assertLessEqual(r.cost.work_units,cap)
                self.assertEqual(set(r.omitted_roles)|{x.constraint.role for x in r.role_reads},set(q.roles))
                for rr in r.role_reads:
                    self.assertEqual(tuple(a.subject for a in rr.alternatives),subjects)
                    for a in rr.alternatives:
                        c=rr.constraint;role=w.schema[c.role];rows=w.lookup(q.context,a.subject,c.role)
                        self.assertEqual(tuple(e.id for e in a.observations),tuple(x.key for x in rows))
                        self.assertEqual((a.score,-a.zone),best[a.subject])
                        if w.entities[a.subject]!=role.domain:status='slot_not_closed'
                        elif role.functional and len({x.obj for x in rows})>1:status='functional_clash'
                        elif not rows:status='open_world_missing'
                        elif not any(c.source_group is None or x.source==c.source_group for x in rows):status='requested_source_not_observed'
                        elif not any((c.source_group is None or x.source==c.source_group) and (c.object is None or x.obj==c.object) for x in rows):status='requested_object_not_observed'
                        else:status='current_closed_slot'
                        self.assertEqual(a.reason,status)
                if r.complete_all_roles:self.assertFalse(r.omitted_roles)

if __name__=='__main__':unittest.main()

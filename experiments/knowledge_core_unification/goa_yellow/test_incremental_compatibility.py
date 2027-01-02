import unittest
from dataclasses import replace
try:
    from .incremental_compatibility import RevisionInput,build_revision_chain
    from .test_grouped_fact_masks import load_actual,make_universe
    from .benchmark_incremental_compatibility import run_chain,make_steps,graph_signature
    from .operators import CompatibilityGraph
except ImportError:
    from incremental_compatibility import RevisionInput
    from test_grouped_fact_masks import load_actual,make_universe
    from benchmark_incremental_compatibility import run_chain,make_steps,graph_signature
    from operators import CompatibilityGraph

class TestIncrementalCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def chain(self,steps,reuse=True):return run_chain(steps,self.verify,reuse)
    def input(self,w,subjects=('x','y','z','b'),roles=None,cap=10000000):
        if roles is None:roles=tuple(r.name for r in w.roles)
        req=self.Request('owner',w.version,'C',roles,1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=100000,max_seeds=16,max_nodes=32,max_rows=32,max_edges=32,max_lookups=32,max_role_checks=64)
        view=self.extract(w,req,eb,owner='owner');assert view.complete
        return RevisionInput(w,view,eb,cap)
    def expected(self,s):
        w,v=s.world,s.view;n=len(v.edges)
        p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        return graph_signature(CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden))
    def test_exhaustive_single_revision_actual_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1)
            w=self.h.Map(entities,roles,obs)
            if len(obs)<len(facts):
                x=next(f for f in facts if f not in obs);changed=w.revise(add=(x,))
            else:changed=w.revise(retract=(obs[0].key,))
            # Note actual slot closure with conflicting alternatives unchanged.
            steps=(self.input(w),self.input(changed));r=self.chain(steps)
            for s,z in zip(steps,r):
                self.assertTrue(z.ok);self.assertEqual(graph_signature(z.graph),self.expected(s))
            self.assertEqual(r[1].reused_pairs,r[1].unchanged_vertices*(r[1].unchanged_vertices-1)//2)
    def test_revisions_and_caps(self):
        for f in ('sparse','dense','forbidden_heavy','typed_chain','mixed'):
            named=make_steps(self.h,self.Request,self.Budget,self.extract,24,f,3814)
            steps=tuple(s for _,s in named);r=self.chain(steps)
            for s,z in zip(steps,r):
                self.assertTrue(z.ok);self.assertEqual(graph_signature(z.graph),self.expected(s))
            self.assertEqual(r[-1].reused_pairs,0)
            self.assertEqual(r[-3].checked_pairs,0) # unrelated scope change
            for i,z in enumerate(r):
                exact=tuple(replace(s,total_budget=o.work) for s,o in zip(steps[:i+1],r[:i+1]))
                self.assertTrue(self.chain(exact)[-1].ok)
                for cap in (0,1,z.work-1):
                    q=self.chain(exact[:-1]+(replace(exact[-1],total_budget=cap),))[-1]
                    self.assertFalse(q.ok);self.assertIsNone(q.graph);self.assertLessEqual(q.work,cap)
    def test_refusal_tamper(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts)
        changed=w.revise(retract=('c',),add=(replace(facts[2],source='changed'),))
        old=self.input(w);cur=self.input(changed);v=cur.view
        variants=(replace(cur,view=old.view),replace(cur,view=replace(v,owner='other')),
                  replace(cur,view=replace(v,complete=False)),replace(cur,view=replace(v,edges=v.edges[:-1])),
                  replace(cur,view=replace(v,edges=tuple(reversed(v.edges)))),
                  replace(cur,view=replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])),
                  replace(cur,view=replace(v,slots=tuple(replace(s,status='observed') if s.status=='conflict' else s for s in v.slots))),
                  self.input(changed,subjects=('x','y','b')),self.input(changed,roles=tuple(reversed(v.roles))))
        for bad in variants:
            q=self.chain((old,bad,cur));self.assertTrue(q[0].ok);self.assertFalse(q[1].ok,q[1]);self.assertIsNone(q[1].graph)
            self.assertTrue(q[2].ok);self.assertEqual(q[2].route,'full')
            self.assertEqual(graph_signature(q[2].graph),self.expected(cur))
    def test_no_external_prior(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);s=self.input(w)
        with self.assertRaises(ValueError):self.chain((s,)*17)
        with self.assertRaises(TypeError):run_chain((s,),self.verify,True,prior='forged')

    def test_domain_target_schema_change(self):
        h=self.h;entities={'x':'T','y':'T','z':'T','b':'T'}
        roles=(h.Role('r','T','T',False),)
        facts=(h.Fact('a','C','x','r','y','s'),h.Fact('b','C','y','r','z','s'))
        w=h.Map(entities,roles,facts)
        revised=h.Map({k:'U' for k in entities},(h.Role('r','U','U',False),),facts)
        steps=(self.input(w),self.input(revised));r=self.chain(steps)
        self.assertTrue(all(x.ok for x in r));self.assertEqual(r[1].reused_pairs,0)
        self.assertEqual(graph_signature(r[1].graph),self.expected(steps[1]))

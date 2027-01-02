import importlib.util
import os
import sys
import unittest
from dataclasses import dataclass
from types import MappingProxyType
from .fact_compatibility import fact_graph, qualified_fact_graph
from .operators import max_clique, max_kplex


@dataclass(frozen=True)
class Role:
    name: str
    domain: str
    target: str
    functional: bool = True

@dataclass(frozen=True)
class Fact:
    key: str
    scope: str
    subject: str
    role: str
    obj: str
    source: str
    origin: str = 'observation'


def fixture(cls=None):
    roles = [('born_in','person','city',True), ('in_region','city','region',True),
             ('likes','person','city',False)]
    records = [('a','C','p','born_in','x','s1'),('b','C','p','born_in','x','s2'),
               ('c','C','p','born_in','y','s3'),('d','C','x','in_region','r','s1'),
               ('e','C','x','in_region','r','s4'),('f','C','p','likes','y','s1'),
               ('g','other','p','born_in','x','s1')]
    entities = {'p':'person','x':'city','y':'city','r':'region'}
    if cls:
        return cls.Map(entities, tuple(cls.Role(*r) for r in roles),tuple(cls.Fact(*f) for f in records))
    from types import SimpleNamespace
    return SimpleNamespace(entities=MappingProxyType(entities),
        schema=MappingProxyType({r[0]:Role(*r) for r in roles}),
        records=MappingProxyType({f[0]:Fact(*f) for f in records}),
        version='v',scope_versions=MappingProxyType({'C':'cv','other':'ov'}))


class TestFactCompatibility(unittest.TestCase):
    def run_checks(self, world):
        opts = {'scope':'C','version':world.version,'scope_version':world.scope_versions['C']}
        x = fact_graph(world, **opts, keys='fedcba', budget=21)
        self.assertTrue(x.complete)
        self.assertEqual(x.work, 21)
        self.assertEqual(x.graph.ids, tuple('abcdef'))
        statuses={(r.left,r.right):r.relation for r in x.pair_receipts}
        self.assertEqual(statuses['a','b'],'same_proposition')
        self.assertEqual(statuses['a','c'],'functional_conflict')
        self.assertEqual(statuses['a','d'],'coobserved_typed_join')
        self.assertEqual(statuses['b','d'],'unknown')
        self.assertEqual(statuses['a','f'],'coobserved_subject')
        self.assertEqual(statuses['d','e'],'same_proposition')
        self.assertEqual(statuses['b','c'],'functional_conflict')
        for fn in (max_clique,lambda g,c:max_kplex(g,c,k=2)):
            y=fn(x.graph,10000)
            self.assertTrue(y.complete)
            self.assertFalse('c' in y.witness and ('a' in y.witness or 'b' in y.witness))
        for budget in range(6,21):
            partial=fact_graph(world,**opts,keys='abcdef',budget=budget)
            self.assertFalse(partial.complete)
            self.assertIsNone(partial.graph)
            self.assertEqual(partial.work,budget)
        for keys in ('aag','ag','az'):
            with self.assertRaises(ValueError):
                fact_graph(world,**opts,keys=keys,budget=30)
        with self.assertRaises(ValueError):
            fact_graph(world,**{**opts,'version':'stale'},keys='ab',budget=3)
        with self.assertRaises(ValueError):
            fact_graph(world,**opts,keys='abcdef',budget=5)

    def test_local_reference(self):
        self.run_checks(fixture())

    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'run with independently obtained pinned HKB core')
    def test_actual_hkb_map(self):
        path=os.environ['GOA_HKB_CORE_PATH']
        spec=importlib.util.spec_from_file_location('goa_hkb_actual_core',path)
        cls=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cls
        spec.loader.exec_module(cls)
        world=fixture(cls);before=world.version
        self.run_checks(world)
        self.assertEqual(world.version,before)
        from .extraction import GraphRequest, ExtractionBudget, extract_view
        from dataclasses import replace
        req=GraphRequest('owner',world.version,'C',('born_in','in_region','likes'),2,
                         subjects=('p',),expected_scope_version=world.scope_versions['C'])
        budget=ExtractionBudget()
        view=extract_view(world,req,budget,owner='owner')
        closed,receipt=qualified_fact_graph(world,view,budget,owner='owner',pair_budget=21)
        self.assertTrue(receipt.ok)
        self.assertEqual(closed.work,21)
        self.assertEqual(closed.graph.ids,tuple('abcdef'))
        for invalid in (replace(view,complete=False),replace(view,edges=view.edges[:-1])):
            with self.assertRaises(ValueError):
                qualified_fact_graph(world,invalid,budget,owner='owner',pair_budget=21)
        with self.assertRaises(ValueError):
            qualified_fact_graph(world,view,budget,owner='wrong',pair_budget=21)
        changed=world.revise(retract=('c',))
        with self.assertRaises(ValueError):
            fact_graph(changed,scope='C',version=world.version,scope_version=world.scope_versions['C'],keys='ab',budget=10)

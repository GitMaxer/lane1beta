"""Actual HKB Map + actual stock native plan, synthetic source join/events only."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import importlib.util,os,sys,unittest
import numpy as np
from .nested_handoff import (resolve_envelope,NestedNativeGuard,NativeDAGInput,DAGSource,DAGCut)
from .nested_reasoning import NestedBudget,nested_reason
from .extraction import ExtractionBudget
from .proofs import Query
from .goa_native import NativeBinding
from .live_cut_guard import FIXTURE
from .test_goa_native_bridge import CUE
from .test_stock_role_transport import LocalOwner
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,HarmonicCode,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView


def load():
    p=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH')
    if not p:return None
    spec=importlib.util.spec_from_file_location('nested_native_hkb',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m


def fixture(core,conflict=False):
    ents={'a':'A','b':'B','c':'C','d':'D','g':'G','d2':'D'}
    roles=tuple(core.Role(*r) for r in [('p','A','B'),('q','B','C'),('r','C','D'),('h','A','C'),('t','A','D'),('g','A','G')])
    rows=[('p0','a','p','b','group-p'),('p1','a','p','b','group-p'),('q0','b','q','c','group-q'),('r0','c','r','d','group-r'),('g0','a','g','g','group-guard')]
    if conflict:rows.append(('r1','c','r','d2','group-other'))
    return core.Map(ents,roles,tuple(core.Fact(k,'ctx',s,p,o,g) for k,s,p,o,g in rows))


class Harness:
    def __init__(self,core):
        self.core=core;self.world=fixture(core)
        self.laws=(core.Law('inner',('p','q'),'h',('g','g'),('fit-inner',)),core.Law('outer',('h','r'),'t',None,('fit-outer',)))
        self.b=NestedBudget();self.v=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
        self.result=self.reason(self.world,Query('a','t'))
        # Explicit fixture authority only. Neither callback is a production
        # HKB certification or a native acquisition join.
        self.kw=dict(cue64=CUE,replay_budget=self.b,verification_budget=self.v,
             qualify_complete=lambda w,r,l:w is self.world and r.status=='conditional_derived' and r.complete and r.values[0].object=='d',
             qualify_law=lambda w,l,n,r:w is self.world and l in self.laws and n.law==l.key)
        self.env=resolve_envelope(self.world,self.result,self.laws,**self.kw)
        self.owner=LocalOwner(1);self.owner.chemistry=SimpleNamespace(tick=7);self.owner.moe_cortex.global_clock_tick=7
        self.bank=NativeKnowledgeCore(1,Layout(),capacity=len(self.env.leaves));rng=np.random.default_rng(42);codes=[]
        for i,leaf in enumerate(self.env.leaves):
            h=HarmonicCode.from_fields(self.bank.layout,tuple(rng.normal(size=n) for n in self.bank.layout.roles));codes.append(h)
            a=self.bank.plan(h,(1.,),(0.,),(0.,)*4,1)
            assert self.bank.acquire('page-'+leaf.fact.id,h,a,Event(h.fingerprint,i+1,0,1,1,.9,True))
        self.view=CoordinateView(self.owner,self.bank);items=[];sources=[]
        for leaf,h in zip(self.env.leaves,codes):
            page=next(p for p in self.bank.pages if p.key=='page-'+leaf.fact.id)
            lease=self.view.compose(*(self.view.address(page.key,r) for r in ('object','relation','context')))
            a=self.bank.plan(h,(1.,),(0.,),(0.,)*4,1)
            bind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,(('object',0),('relation',0),('context',0)),a.weights[0])
            items.append(NativeDAGInput(leaf.node,leaf.ordinal,bind,lease,a))
            sources.append(DAGSource(leaf.fact.id,leaf.independence_group,sha256(leaf.fact.id.encode()).hexdigest(),lease.h.fingerprint,tuple((x.key,x.role,x.revision,x.page_sha,x.event,x.field_sha) for x in lease.addresses),a.zones,a.weights,a.energy,lease.lineage,lease.context_epoch))
        self.inputs=tuple(items);self.auth=object();self.clock=object();self.cut=DAGCut(FIXTURE,self.auth,self.clock,self.world,self.owner,self.bank,10,7,7,self.env.snapshot,self.bank.revision,self.env.seal,tuple(sources))
        self.before=self.bank.fingerprint()
    def reason(self,w,q):return nested_reason(w,q,self.laws,owner='owner',context='ctx',expected_generation=w.version,expected_scope_version=w.scope_versions['ctx'],budget=self.b)
    def guard(self,**kwargs):
        p=dict(capture_current=lambda:self.cut,authority=self.auth,clock=self.clock,owner=self.owner,bank=self.bank,view=self.view,allow_fixture=True);p.update(kwargs);return NestedNativeGuard(**p)
    def issue(self,g,inputs=None,**kwargs):
        kw=self.kw.copy();kw.update(kwargs);return g.issue(self.world,self.result,self.laws,self.inputs if inputs is None else inputs,**kw)


class NestedHandoff(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('HKB_CORE_FILE exact pinned core required')
    def test_exact_dag_guard_groups_and_stock_roles(self):
        x=Harness(self.core);g=x.guard();t=x.issue(g);fresh=g.consume(t)
        self.assertEqual(fresh.envelope,x.env);self.assertEqual(len(fresh.envelope.laws),2)
        self.assertEqual([l.law for l in fresh.envelope.laws],['inner','outer'])
        self.assertEqual([s.leaf.fact.id for s in fresh.steps],['p0','p1','q0','g0','r0'])
        self.assertEqual([s.leaf.independence_group for s in fresh.steps][:2],['group-p']*2)
        self.assertEqual(len(fresh.envelope.input64),512);self.assertEqual(len(fresh.steps)*3,15)
        self.assertEqual(x.bank.fingerprint(),x.before);self.assertFalse(fresh.execution_permitted)
        root=fresh.envelope.nodes[-1];self.assertEqual(root.law,'outer');self.assertEqual(len(root.children),2)
        inner=next(n for n in fresh.envelope.nodes if n.law=='inner');self.assertIsNotNone(inner.observed_guard)
        with self.assertRaises(ValueError):g.consume(t)
    def test_missing_authority_conflict_and_incomplete(self):
        x=Harness(self.core)
        for kwargs in (dict(qualify_complete=None),dict(qualify_complete=lambda *a:False),dict(qualify_law=None),dict(qualify_law=lambda *a:False)):
            with self.assertRaises(ValueError):x.issue(x.guard(),**kwargs)
        w=fixture(self.core,True);r=x.reason(w,Query('a','t'))
        self.assertEqual(r.status,'refused')
        with self.assertRaises(ValueError):resolve_envelope(w,r,x.laws,**x.kw)
        for r in (replace(x.result,complete=False),replace(x.result,values=x.result.values*2),replace(x.result,nodes=x.result.nodes[:-1])):
            with self.assertRaises(ValueError):resolve_envelope(x.world,r,x.laws,**x.kw)
    def test_bad_mapping_and_cut_controls(self):
        for kind in ('permuted','missing','duplicate','wrong-binding','wrong-lease','stale-source','bad-group','bad-event','fixture-live'):
            with self.subTest(kind=kind):
                x=Harness(self.core);i=x.inputs;g=x.guard()
                if kind=='permuted':i=i[::-1]
                elif kind=='missing':i=i[:-1]
                elif kind=='duplicate':i=(i[0],)+i[:-1]
                elif kind=='wrong-binding':i=(replace(i[0],binding=i[1].binding),)+i[1:]
                elif kind=='wrong-lease':i=(replace(i[0],lease=i[1].lease),)+i[1:]
                elif kind=='stale-source':x.cut=replace(x.cut,sources=(replace(x.cut.sources[0],activation_source='f'*64),)+x.cut.sources[1:])
                elif kind=='bad-group':x.cut=replace(x.cut,sources=(replace(x.cut.sources[0],group='foreign'),)+x.cut.sources[1:])
                elif kind=='bad-event':x.cut=replace(x.cut,sources=(replace(x.cut.sources[0],addresses=x.cut.sources[0].addresses[::-1]),)+x.cut.sources[1:])
                else:g=x.guard(allow_fixture=False)
                with self.assertRaises(ValueError):x.issue(g,i)
    def test_aba_source_receipt_and_physical_clock(self):
        for kind in ('epoch','same-digest','receipt','clock','forgery'):
            x=Harness(self.core);g=x.guard();t=x.issue(g)
            if kind=='epoch':x.cut=replace(x.cut,epoch=x.cut.epoch+2)
            elif kind=='same-digest':
                w=fixture(self.core);self.assertEqual(w.version,x.world.version);self.assertIsNot(w,x.world);x.cut=replace(x.cut,world=w)
            elif kind=='receipt':x.cut=replace(x.cut,sources=(replace(x.cut.sources[0],receipt_sha='a'*64),)+x.cut.sources[1:])
            elif kind=='clock':x.owner.moe_cortex.global_clock_tick+=1
            else:t=replace(t)
            with self.assertRaises(ValueError):g.consume(t)
            with self.assertRaises(ValueError):g.consume(t)
    def test_shared_dag_reuse_not_duplicate_geometry(self):
        c=self.core;w=c.Map({'a':'A'},tuple(c.Role(p,'A','A') for p in ('p','h','t')),(c.Fact('p0','ctx','a','p','a','source'),))
        laws=(c.Law('inner',('p','p'),'h'),c.Law('outer',('h','h'),'t'))
        x=Harness(c);r=nested_reason(w,Query('a','t'),laws,owner='owner',context='ctx',expected_generation=w.version,expected_scope_version=w.scope_versions['ctx'],budget=x.b)
        kw=dict(x.kw,qualify_complete=lambda *a:True,qualify_law=lambda *a:True)
        e=resolve_envelope(w,r,laws,**kw)
        self.assertEqual(len(e.nodes),3);self.assertEqual(len(e.leaves),1)
        for n in e.nodes[1:]:self.assertEqual(n.children,(e.nodes[e.nodes.index(n)-1].id,)*2)

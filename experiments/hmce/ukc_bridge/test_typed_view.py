import unittest, numpy as np
from knowledge_core import KnowledgeCore,Evidence,Cue
from test_knowledge_core import cue,row
from typed_atlas import Atlas,Owner,CategorySpec,ParameterSpec,Span,Source,IdentityWitness,Category,Parameter
from typed_view import TypedKnowledgeView
def src(a,id='a-source',rev=0,positive=True,lo=.2,hi=.4):
    raw=b'x red mass'
    return Source(id,rev,id,raw,(IdentityWitness(a,Span(0,1,b'x')),),(Category(a,'color','red',positive,Span(2,5,b'red')),Parameter(a,'mass','kg',lo,hi,Span(6,10,b'mass'))))
class TestBridge(unittest.TestCase):
    def setUp(self):
        k=KnowledgeCore()
        for i in ('a','red','x','y'):k.add_anchor(i,np.ones(64)) # intentionally identical geometry
        row(k,'s','r',('a','red','x'))
        self.q=(cue(k,'s','agent','a'),);self.k=k
        self.o=Owner('test');a=Atlas(self.o,categories=(CategorySpec('color'),),parameters=(ParameterSpec('mass','float64','kg',0.,1.),))
        self.atlas=a;self.x=a.mint(self.o,'x');self.y=a.mint(self.o,'y')
        self.p=a.register(self.o,src(self.x));self.b=TypedKnowledgeView(k,a,self.o)
        self.b.bind('x',self.x,self.p)
    def view(self):return self.b.query('s',self.q,'object',categories=('color','missing'),parameters=('mass',))
    def cur(self,v):return self.b.current(v,'s',self.q,'object',categories=('color','missing'),parameters=('mass',))
    def test_typed_and_identity_invariant(self):
        v=self.view();self.assertEqual(v.status,'observed_with_typed_view')
        self.assertEqual(v.ukc_answer.identity,'x');self.assertEqual(v.categories[0][1].label('red').status,'observed')
        self.assertEqual(v.categories[1][1].status,'unknown_schema');self.assertEqual(v.parameters[0][1].compatible_interval,(.2,.4))
        self.assertTrue(self.cur(v));self.assertFalse(v.execution_permitted)
        self.assertEqual(self.k.anchors.digest('x'),self.k.anchors.digest('y'));self.assertNotEqual(self.k.anchors.index('x'),self.k.anchors.index('y'))
    def test_no_geometry_identity_substitution(self):
        with self.assertRaises(ValueError):self.b.bind('y',self.x,self.p)
        with self.assertRaises(ValueError):self.b.bind('y',self.y,self.p)
        self.assertEqual(self.b.query('s',(Cue('agent','a',(('fake','g'),)),),'object').status,'candidate_only')
    def test_typed_conflict_and_revoke(self):
        v=self.view();prior_digest=self.k.anchors.digest('x')
        bad=self.atlas.register(self.o,src(self.x,'b-source',positive=False,lo=.7,hi=.8))
        w=self.view();self.assertFalse(self.cur(v));self.assertEqual(w.categories[0][1].status,'conflict');self.assertEqual(w.parameters[0][1].status,'conflict')
        self.assertEqual(prior_digest,self.k.anchors.digest('x'));self.atlas.revoke(self.o,bad);self.assertTrue(self.cur(v))
        self.atlas.revoke(self.o,self.p);self.assertFalse(self.cur(v));self.assertEqual(self.view().status,'typed_binding_unavailable')
    def test_relation_revision_invalidates(self):
        v=self.view();self.k.observe(Evidence('s','bad','r','w0','g1',0,'replace',tuple(zip(self.k.roles,('a','red','y')))))
        self.assertFalse(self.cur(v));self.assertEqual(self.view().status,'conflict')
    def test_unrelated_source_unchanged(self):
        v=self.view();self.atlas.register(self.o,src(self.y,'y-source'));self.assertTrue(self.cur(v))
    def test_rebind_exact_revision_same_identity(self):
        v=self.view();p=self.atlas.register(self.o,src(self.x,rev=1),expected_prior=0)
        self.assertFalse(self.cur(v));self.assertEqual(self.view().status,'typed_binding_unavailable')
        self.b.bind('x',self.x,p);self.assertTrue(self.cur(self.view()));self.assertFalse(self.cur(v))
if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.qualified_typed_stream import QualifiedTypedStream
from knowledge_core import KnowledgeCore,Cue
from typed_atlas import Atlas,Category,CategorySpec,IdentityWitness,Owner,Source,Span
from typed_view import TypedKnowledgeView

class QualifiedStreamTests(unittest.TestCase):
    def setUp(self):
        self.k=KnowledgeCore();self.owner=Owner('typed-input');self.a=Atlas(self.owner,categories=(CategorySpec('mode',exclusive=True),));self.b=TypedKnowledgeView(self.k,self.a,self.owner);self.stream=QualifiedTypedStream(self.b,'s','attribute','object','mode',('literal','metaphor'));self.pins={}
    def make(self,name,kind,vector,group_prefix=None,two=True):
        self.k.add_anchor(name,vector);a=self.a.mint(self.owner,name);g=group_prefix or name;raw=b'x label';pins=[]
        for i in range(2 if two else 1):pins.append(self.a.register(self.owner,Source(f'{name}-type{i}',0,f'{g}-type{i}',raw,(IdentityWitness(a,Span(0,1,b'x')),),(Category(a,'mode',kind,True,Span(2,7,b'label')),))))
        self.b.bind(name,a,pins[0]);self.pins[name]=pins;wit=tuple((f'{name}-cue{i}',f'{g}-cue{i}')for i in range(2));
        for e,j in wit:self.k.observe_cue('s',name,'attribute',name,e,j)
        return Cue('attribute',name,wit,name)
    def test_exact_input_type_not_target_and_revocation(self):
        x=self.make('x','literal',np.eye(64)[0]);r=self.stream.qualify(x);self.assertEqual(r.category,'literal');self.assertTrue(self.stream.current(r));self.assertEqual(self.k.query('s',(x,),'object').status,'unknown')
        self.a.revoke(self.owner,self.pins['x'][1]);self.assertFalse(self.stream.current(r));self.assertEqual(self.stream.predict(x).status,'input_type_unqualified')
    def test_unknown_or_single_source_not_admitted(self):
        x=self.make('x','literal',np.eye(64)[0],two=False)
        with self.assertRaises(ValueError):self.stream.qualify(x)
        self.assertEqual(self.stream.predict(x).status,'input_type_unqualified')
    def test_whole_window_revocation_and_no_cross_type_relabel(self):
        x=self.make('x','literal',np.eye(64)[0]);y=self.make('y','literal',np.eye(64)[1]);z=self.make('z','metaphor',np.eye(64)[2]);
        self.stream.extend(((x,y),));self.assertEqual(self.stream.stale,())
        with self.assertRaises(ValueError):self.stream.extend(((x,z),))
        self.assertEqual(len(self.stream._windows),1);self.a.revoke(self.owner,self.pins['y'][0]);self.assertEqual(self.stream.stale,(('x','y'),));self.assertEqual(self.stream.spaces,0)
    def test_shared_source_group_refused_before_commit(self):
        x=self.make('x','literal',np.eye(64)[0],group_prefix='replay');y=self.make('y','literal',np.eye(64)[1],group_prefix='replay');self.stream.extend(((x,),))
        with self.assertRaises(ValueError):self.stream.extend(((y,),),calibration=True)
        self.assertEqual(len(self.stream._windows),1)
    def test_conflict_and_foreign_receipt(self):
        x=self.make('x','literal',np.eye(64)[0]);r=self.stream.qualify(x);a=self.b._bindings['x'].anchor;raw=b'x label';self.a.register(self.owner,Source('conflict',0,'new',raw,(IdentityWitness(a,Span(0,1,b'x')),),(Category(a,'mode','metaphor',True,Span(2,7,b'label')),)))
        self.assertFalse(self.stream.current(r));self.assertFalse(QualifiedTypedStream(self.b,'s','attribute','object','mode',('literal','metaphor')).current(r))

import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.source_typed_perception import SourceTypedPerception,source_signal
from experiments.knowledge_core_unification.hmce import Profile
from knowledge_core import KnowledgeCore,Cue
from test_knowledge_core import cue,row
from typed_atlas import Atlas,Category,CategorySpec,IdentityWitness,Owner,Parameter,ParameterSpec,Source,Span
from typed_view import TypedKnowledgeView

class Fixture:
    def __init__(self,seed=4211,target_seed=5227,random_labels=False,n=24):
        rng=np.random.default_rng(seed);trng=np.random.default_rng(target_seed);yrng=np.random.default_rng(seed+991)
        self.core=KnowledgeCore();self.owner=Owner('input-typed')
        self.atlas=Atlas(self.owner,categories=(CategorySpec('topology'),),parameters=(ParameterSpec('confidence','float64','1',0.,1.),))
        self.view=TypedKnowledgeView(self.core,self.atlas,self.owner);self.core.add_anchor('term',rng.normal(size=64));self.examples=[];self.held=[];self.pins=[]
        for i in range(2*n):
            latent=i%2;y=int(yrng.integers(2)) if random_labels else latent;v=np.eye(64)[latent]+rng.normal(scale=.03,size=64);name=f'cue{i}';self.core.add_anchor(name,v)
            c=(cue(self.core,'s','attribute',name,n=f'q{i}'),)
            if i>=n:self.held.append((c,y));continue
            target=f'answer{i}';self.core.add_anchor(target,trng.normal(size=64));row(self.core,'s',f'row{i}',('term',name,target));self.examples.append(c)
            a=self.atlas.mint(self.owner,target);raw=b'x hub trust';label=bool(y)
            pin=self.atlas.register(self.owner,Source(target,0,target,raw,(IdentityWitness(a,Span(0,1,b'x')),),(Category(a,'topology','hub',label,Span(2,5,b'hub')),Parameter(a,'confidence','1',1.,1.,Span(6,11,b'trust')))))
            self.view.bind(target,a,pin);self.pins.append(pin)
        self.model=SourceTypedPerception(self.view,'s','object',tuple(self.examples))

class SourceTests(unittest.TestCase):
    def test_exact_target_vector_independence_on_unseen_sources(self):
        a,b=Fixture(target_seed=123),Fixture(target_seed=456)
        self.assertNotEqual(a.core.anchors.digest('answer0'),b.core.anchors.digest('answer0'))
        for (c,y),(d,_)in zip(a.held,b.held):
            x,z=a.model.estimate(c),b.model.estimate(d)
            self.assertEqual(x,z);self.assertEqual(x.status,'candidate_only');self.assertEqual(dict(x.profile.categories)['hub']>.5,bool(y));self.assertFalse(x.execution_permitted or x.authority)
            # Held cues are registered but the underlying fact is not known.
            self.assertEqual(a.core.query('s',c,'object').status,'unknown')
    def test_wrong_or_copied_receipt_refused(self):
        a=Fixture();c=a.held[0][0][0];bad=Cue(c.role,c.identity,((c.witnesses[0][0],'wrong'),c.witnesses[1]),c.query_id)
        self.assertEqual(a.model.estimate((bad,)).status,'input_unqualified')
        self.assertEqual(a.model.estimate((cue(a.core,'s','object','answer0'),)).status,'input_unqualified')
    def test_role_order_is_schema_not_argument_order(self):
        a=Fixture();core=a.core
        x=cue(core,'s','agent','cue0',n='role');y=cue(core,'s','attribute','cue1',n='role')
        r,z=source_signal(core,'s',(x,y),'object');r2,z2=source_signal(core,'s',(y,x),'object');self.assertEqual(r,r2);self.assertEqual(z.tobytes(),z2.tobytes())
        x2=cue(core,'s','agent','cue1',n='swapped');y2=cue(core,'s','attribute','cue0',n='swapped');_,z3=source_signal(core,'s',(x2,y2),'object');self.assertFalse(np.array_equal(z,z3));self.assertEqual(a.model.estimate((x,y)).status,'unseen_role_signature')
    def test_revoked_training_pin_refuses(self):
        a=Fixture();self.assertEqual(a.model.estimate(a.held[0][0]).status,'candidate_only');a.atlas.revoke(a.owner,a.pins[0]);self.assertEqual(a.model.estimate(a.held[0][0]).status,'training_evidence_unavailable')
    def test_duplicate_training_occurrence_refuses(self):
        a=Fixture();d=SourceTypedPerception(a.view,'s','object',tuple(a.examples+[a.examples[0]]));self.assertEqual(d.estimate(a.held[0][0]).status,'training_evidence_unavailable')
    def test_same_feature_opposite_typed_labels_refuse_axis(self):
        a=Fixture();core=a.core;vec=core.anchors.code('cue0');core.add_anchor('duplicate-geometry',vec);core.add_anchor('label-opposite',np.eye(64)[4]);row(core,'s','duplicate-row',('term','duplicate-geometry','label-opposite'));c=(cue(core,'s','attribute','duplicate-geometry'),)
        target=a.atlas.mint(a.owner,'label-opposite');raw=b'x hub trust';pin=a.atlas.register(a.owner,Source('duplicate-row',0,'dup',raw,(IdentityWitness(target,Span(0,1,b'x')),),(Category(target,'topology','hub',True,Span(2,5,b'hub')),Parameter(target,'confidence','1',1.,1.,Span(6,11,b'trust')))));a.view.bind('label-opposite',target,pin)
        d=SourceTypedPerception(a.view,'s','object',tuple(a.examples+[c]));e=d.estimate(a.examples[0]);self.assertEqual(e.status,'ambiguous_or_insufficient_support');self.assertFalse(e.profile.categories)

"""RFC13 regression: no leakage, collision-safe compression, exact restoration."""
import json
from hashlib import sha256
from types import SimpleNamespace
import unittest
import numpy as np
from emergent_roles import ActivityWindow,Pulse,RolePrediction
from semantic_atlas import (AnchorStore,RoleBinding,PairSchema,infer_binding,observation,fit_atlas,
                            fit_fixed,FacetModel,ReversibleAtlasIndex,restore_atlas,_data,_json)
from atlas_adaptation import AtlasPortfolio,refit_operator,restore_portfolio,CompactAtlasPlasticity,restore_compact_plasticity


class SemanticAtlasTests(unittest.TestCase):
    def setUp(self):
        self.schema=PairSchema(("a","b","c","d"),.01)
        self.rng=np.random.default_rng(42)

    def partition(self,name,n=5,sign=1,constant=False):
        result=[];stores=[]
        for i in range(n):
            world=f"{name}:{i}";vectors=self.rng.normal(size=(28,16))
            ids=tuple(f"{world}:{j}" for j in range(len(vectors)))
            store=AnchorStore(world,dict(zip(ids,vectors)));bindings=[]
            for j in range(24):
                anchor=tuple(ids[k] for k in self.rng.choice(len(ids),4,replace=False))
                b=RoleBinding(f"{world}:e{j}",world,self.schema.roles,anchor)
                q=self.schema.encode(store,b)
                y=(1.,2.) if constant else (sign*(q[0]+.5*q[4])*.01,sign*(q[4]-.3*q[0])*.01)
                result.append(observation(self.schema,store,b,y));bindings.append(b)
            stores.append((store,bindings))
        return result,stores

    def fitted(self):
        tr,_=self.partition("train",8);va,_=self.partition("val");ca,_=self.partition("cal")
        r=fit_atlas(self.schema,"bank",tr,va,ca,max_facets=4,retained_gain=.96,reg=.005)
        self.assertTrue(r.model.promoted);self.assertEqual(set(r.model.facets),{0,4})
        return r.model,tr,va,ca

    def test_selected_facets_and_prediction(self):
        model,tr,va,ca=self.fitted();te,stores=self.partition("heldout")
        self.assertLess(len(model.facets),model.schema.count)
        for store,bindings in stores:
            for b in bindings:
                row=next(x for x in te if x.binding==b)
                self.assertEqual(model.code(store,b),tuple(row.code[i] for i in model.facets))
                np.testing.assert_allclose(model.predict(store,b),row.future,atol=.008)

    def test_world_balancing_and_no_partition_leakage(self):
        tr,_=self.partition("train");va,_=self.partition("val");ca,_=self.partition("cal")
        _,_,w,_,_=_data(self.schema,tr[:-10])
        a={}
        for r,q in zip(tr[:-10],w):a[r.binding.world]=a.get(r.binding.world,0.)+q
        self.assertEqual(len(a),5);np.testing.assert_allclose(list(a.values()),.2)
        with self.assertRaises(ValueError):fit_atlas(self.schema,"bank",tr,tr,ca,max_facets=4)
        with self.assertRaises(ValueError):fit_atlas(self.schema,"bank",tr,va,va,max_facets=4)
        bad=list(tr);bad[-1]=bad[0]
        with self.assertRaises(ValueError):_data(self.schema,bad)

    def test_null_future_rejects_compression(self):
        tr,_=self.partition("null-tr",constant=True);v,_=self.partition("null-va",constant=True);c,_=self.partition("null-cal",constant=True)
        r=fit_atlas(self.schema,"bank",tr,v,c,max_facets=4)
        self.assertFalse(r.model.promoted);self.assertEqual(len(r.model.facets),self.schema.count)

    def test_collision_exact_lookup_and_scope(self):
        s=PairSchema(("a","b","c"),.01)
        store=AnchorStore("world",{"a":[1,0,0],"b":[0,1,0],"c":[0,0,1],"d":[1,1,0]})
        m=FacetModel(s,"bank",(0,),np.zeros(1),np.ones(1),np.zeros(1),np.ones(1),np.ones((1,1)),0.,0.,1.,True)
        a=RoleBinding("one","world",s.roles,("a","b","c"))
        b=RoleBinding("two","world",s.roles,("a","b","d"))
        duplicate=RoleBinding("same","world",s.roles,a.anchors)
        missing=RoleBinding("other","world",s.roles,("b","a","c"))
        i=ReversibleAtlasIndex(m,store)
        for binding in (a,b,duplicate):i.add(binding)
        self.assertEqual(m.code(store,a),m.code(store,b))
        self.assertNotEqual(s.encode(store,a),s.encode(store,b))
        q=i.exact(a);self.assertEqual(q.matches,("one","same"));self.assertEqual(q.candidates,3)
        self.assertEqual(q.dot_products,5) # 1 compact + 2 omitted query + 2 candidate
        self.assertEqual(i.exact(b).matches,("two",))
        self.assertEqual(i.exact(missing).matches,("one","same")) # Gram symmetry, not semantic identity
        refused=i.exact(a,max_candidates=2);self.assertFalse(refused.complete);self.assertEqual(refused.matches,())
        i.remove("same");self.assertEqual(i.exact(a).matches,("one",))
        with self.assertRaises(ValueError):i.add(a)
        with self.assertRaises(ValueError):m.code(store,RoleBinding("z","foreign",s.roles,a.anchors))
        self.assertEqual(i.coordinate_payload_bytes,4);self.assertEqual(i.dense_coordinate_payload_bytes,12)
        with self.assertRaises(ValueError):store.vectors[0,0]=2

    def test_role_inference_abstains_not_row_assignment(self):
        w=ActivityWindow(("x","y","z"),1,(Pulse(0,"x","y",2),Pulse(0,"y","z",2),Pulse(0,"z","x",2)),np.zeros((3,1)))
        def bank(ids):
            return SimpleNamespace(role_ids=("r3","r1","r2"),predict=lambda x:tuple(RolePrediction(i,0.,1.,"ok") for i in ids))
        b=infer_binding(bank(("r3","r1","r2")),"w","e",w)
        self.assertEqual(b.binding.anchors,("y","z","x"))
        for ids,why in ((("r1","r1","r3"),"duplicate_role"),(("r1",None,"r3"),"unsupported_role")):
            self.assertEqual(infer_binding(bank(ids),"w","e",w).reason,why)

    def test_atlas_restore_is_canonical_and_pinned(self):
        model,*_=self.fitted();blob,digest=model.checkpoint()
        restored=restore_atlas(blob,expected_digest=digest,role_snapshot="bank")
        self.assertEqual(restored.checkpoint(),(blob,digest))
        with self.assertRaises(ValueError):restore_atlas(blob,expected_digest=digest,role_snapshot="other")
        v=json.loads(blob);v["payload"]["facets"]=[0,0];v["sha256"]=sha256(_json(v["payload"])).hexdigest()
        with self.assertRaises(ValueError):restore_atlas(_json(v),expected_digest=v["sha256"],role_snapshot="bank")

    def test_refit_and_prequential_portfolio_exact_restore(self):
        parent,*_=self.fitted();tr,_=self.partition("refit-tr",sign=-1);ca,_=self.partition("refit-ca",sign=-1)
        refit=refit_operator(parent,tr,ca,reg=.005)
        self.assertTrue(refit.accepted);self.assertEqual(refit.model.facets,parent.facets)
        self.assertLess(refit.candidate_loss,refit.parent_loss*.05)
        p=AtlasPortfolio(parent);p.add(refit)
        held,stores=self.partition("stream",4,sign=-1)
        outcomes={r.binding.event:r.future for r in held}
        prev=[]
        for i,(store,bindings) in enumerate(stores):
            t=p.issue(store,bindings);prev.append(t.active)
            self.assertEqual(t.pair_products,len(bindings)*len(parent.facets)) # shared union, not double
            with self.assertRaises(ValueError):p.checkpoint()
            with self.assertRaises(ValueError):p.observe(t,{})
            p.observe(t,{b.event:outcomes[b.event] for b in bindings})
            blob,digest=p.checkpoint()
            p=restore_portfolio(blob,expected_digest=digest,role_snapshot="bank")
            self.assertEqual(p.checkpoint(),(blob,digest))
            with self.assertRaises(ValueError):p.issue(store,bindings)
        self.assertEqual(prev,[0,0,1,1])

    def test_autonomous_compact_refit_and_pending_buffer_checkpoint(self):
        parent,*_=self.fitted()
        r,stores=self.partition("unlabelled-shift",10,sign=-1)
        actual={x.binding.event:x.future for x in r}
        p=CompactAtlasPlasticity(AtlasPortfolio(parent),reg=.005)
        restored=None
        for i,(store,bindings) in enumerate(stores):
            t=p.issue(store,bindings)
            rec=p.observe(t,{b.event:actual[b.event] for b in bindings})
            if restored is not None:
                ticket=restored.issue(store,bindings)
                self.assertEqual(ticket.active,t.active)
                self.assertEqual(restored.observe(ticket,{b.event:actual[b.event] for b in bindings}),rec)
            if i==3:
                self.assertGreater(len(p.failed),0)
                data,digest=p.checkpoint()
                restored=restore_compact_plasticity(data,expected_digest=digest,role_snapshot="bank")
                self.assertEqual(restored.checkpoint(),(data,digest))
        self.assertEqual(p.births,1);self.assertEqual(p.proposals,1);self.assertEqual(len(p.portfolio.models),2)
        self.assertEqual(p.portfolio.active,1)
        self.assertEqual(p.checkpoint(),restored.checkpoint())

    def test_refit_will_not_relabel_current_world(self):
        parent,*_=self.fitted();tr,_=self.partition("same",sign=-1)
        with self.assertRaises(ValueError):refit_operator(parent,tr,tr)

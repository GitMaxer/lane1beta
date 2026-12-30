import unittest
import numpy as np
from .space import State,observation,fit,Bank,LocalZones,learn_metric,PIN,Geometry,digest
from .resonance import learn_crossview,learn_transport


def state(x,source='x',mask=None):
    x=np.asarray(x,float);k=np.ones(x.shape,bool) if mask is None else mask
    return observation(np.where(k,x,0.),k,source)


class GlobalSpace(unittest.TestCase):
    def test_exact_independent_dimension_interventions(self):
        # Construct independent global-coordinate interventions: for each
        # degree, hold all other coordinates and all local zones unchanged.
        for width in (64,256,512):
            v=[];mask=np.zeros((8,64),bool);mask[:width//64]=True
            for i in range(width):
                x=np.zeros((8,64));x.reshape(-1)[i]=.5
                v.append(state(x,str(i),mask).lift(width)[0])
            self.assertEqual(np.linalg.matrix_rank(np.asarray(v)),width)
    def test_nested_lossless_and_local_independence(self):
        for seed in (8311,8317):
            r=np.random.default_rng(seed);x=r.uniform(-1,1,(8,64));k=r.random((8,64))>.2;s=state(x,str(seed),k)
            a,m=s.lift(512)
            for w in (64,256,512):
                b,n=s.lift(w);np.testing.assert_array_equal(b,a[:w]);np.testing.assert_array_equal(n,m[:w]);restored=State.from_payload(w,s.payload(w),s.receipts[:w//64],schema_pin=PIN);np.testing.assert_array_equal(restored.values,s.narrow(w).values);np.testing.assert_array_equal(restored.known,s.narrow(w).known)
            for vertices in (3,5,7):
                z=LocalZones.from_state(s,vertices);self.assertEqual(z.occupancy.shape,(64,vertices));self.assertEqual(s.lift(256)[0].size,256);np.testing.assert_array_equal(s.base[0],x[0].astype(np.float32)*k[0])
            self.assertEqual(len(s.payload(256)),1056);self.assertEqual(len(s.payload(512)),2112)
    def test_unknown_zero_and_receipt_rejection(self):
        x=np.zeros((8,64));k=np.zeros((8,64),bool);k[0,0]=True;k[1,0]=True
        with self.assertRaises(ValueError):State(x,k,('a'*64,'a'*64)+(None,)*6)
        x[7,0]=1
        with self.assertRaises(ValueError):State(x,k,('a'*64,'b'*64)+(None,)*6)
        s=state(x,'valid',k)
        with self.assertRaises(ValueError):State.from_payload(64,s.payload(64),s.receipts[:1],schema_pin='wrong')
    def test_same_base_distinct_extension(self):
        x=np.zeros((8,64));a=x.copy();b=x.copy();a[4:]=.8;b[4:]=-.8
        s=state(a,'a');t=state(b,'b');bank=Bank([fit('a',[('g1',s),('g2',s)]),fit('b',[('g1',t),('g2',t)])])
        self.assertEqual(bank.route(s,'64').status,'abstain');self.assertEqual(bank.route(s,'256').status,'abstain');self.assertEqual(bank.route(s,'512').candidate,'a');self.assertEqual(bank.route(s).width,512);self.assertEqual(bank.route(s.narrow(256)).width,256)
        self.assertIsNone(bank.route(s.narrow(256)).candidate)
        self.assertFalse(bank.route(s).execution_permitted)
    def test_unknown_neutral_different(self):
        x=np.zeros((8,64));k=np.zeros((8,64),bool);k[0,0]=True
        s=state(x,'known',k);q=state(x,'unknown',np.zeros_like(k));self.assertNotEqual(s.payload(64),q.payload(64));bank=Bank([fit('x',[('g1',s),('g2',s)])]);self.assertEqual(bank.route(q).status,'no_overlap')
    def test_group_balance(self):
        a=state(np.ones((8,64))*.5,'a');b=state(-np.ones((8,64))*.5,'b')
        p=fit('x',[('a',a),('b',b)]);q=fit('x',[('a',a)]*30+[('b',b)]);np.testing.assert_array_equal(p.state.values,q.state.values);np.testing.assert_array_equal(p.support,q.support)


class MicrozoneAndFeedback(unittest.TestCase):
    def test_geometries_learned_per_category_and_inverse(self):
        for seed in (8311,8317):
            r=np.random.default_rng(seed);rows=[(str(i),state(r.uniform(-1,1,(8,64)),str(i))) for i in range(12)]
            for k in (3,5,7):
                m=learn_metric(rows,vertices=k);self.assertGreater(float(np.max(abs(m.rotation[0]-m.rotation[1]))),.01);self.assertNotEqual(m.version,learn_metric(rows[:-1],vertices=k).version)
                z=LocalZones.from_state(rows[0][1],k);c,known=m.encode(z);np.testing.assert_allclose(m.decode(c,known).occupancy,z.occupancy,atol=1e-12);self.assertEqual(m.distance(z,z),0.)
    def test_feedback_not_authority_and_fixed_budget(self):
        r=np.random.default_rng(8311);rows=[]
        for i in range(14):
            x=r.uniform(-1,1,(8,64));x[0]=x[4];rows.append((str(i),state(x,str(i))))
        model=learn_crossview(rows);x=r.uniform(-1,1,(8,64));k=np.ones_like(x,bool);k[0,:20]=False;s=state(x,'held',k);before=s.sha
        y=model.project(s,512,budget=5);self.assertEqual(y.delta.shape,(64,));self.assertTrue(np.all(y.delta[:20]==0));self.assertLessEqual(y.sdr.sum(),5);self.assertEqual(s.sha,before);self.assertFalse(y.execution_permitted)
        transport=learn_transport([(g,f,np.roll(f.values[0],3)) for g,f in rows]);v=transport.project(s,512,feedback=y);self.assertAlmostEqual(float(np.linalg.norm(v)),1,places=6)
        empty=state(x,'unknown',np.zeros_like(k));self.assertIsNone(transport.project(empty,512));self.assertEqual(model.project(empty,512).known.sum(),0)
        with self.assertRaises(ValueError):transport.project(empty,512,feedback=y)
        with self.assertRaises(ValueError):transport.project(s,256,feedback=y)


class NativeHook(unittest.TestCase):
    def test_default_off_exact_owner_no_grant_and_silent(self):
        import torch
        from ziwago.core.semantic_resonance import ResonanceBinding,apply_resonance
        o=object();other=object();x=torch.zeros(64);x[0]=1;h=torch.zeros(64);h[1]=1
        self.assertIs(apply_resonance(o,x),x)
        b=ResonanceBinding(o,occurrence='a'*64,model='b'*64,hint=h,grant=False)
        with b.activate():self.assertIs(apply_resonance(o,x),x)
        b=ResonanceBinding(o,occurrence='a'*64,model='b'*64,hint=h,grant=True)
        with b.activate():
            self.assertIs(apply_resonance(other,x),x);z=torch.zeros(64);self.assertIs(apply_resonance(o,z),z);y=apply_resonance(o,x);self.assertGreater(float((y-x).norm()),0);self.assertAlmostEqual(float(y.norm()),1,places=6)
        self.assertIs(apply_resonance(o,x),x)
        sham=ResonanceBinding(o,occurrence='a'*64,model='b'*64,hint=h,grant=True,mode='sham')
        with sham.activate():self.assertFalse(torch.equal(apply_resonance(o,x),y))


class LiveRead(unittest.TestCase):
    def test_wrong_candidate_and_source_revision_never_become_authority(self):
        from .bridge import live_read,base_from_frame
        from ...microfield.test_microfield import fixture
        from ..schema import INDEX
        from knowledge_core import Cue
        k,q,o,a,t,other,b,rec,ident=fixture(8311)
        rec(t,'a',0,[('duration',15,'ms')],cats=[('hub',True)]);rec(t,'b',0,[('duration',15,'ms')],cats=[('hub',True)])
        s=state(np.ones((8,64))*.5,'wrong');route=Bank([fit('other',[('g1',s),('g2',s)])]).route(s)
        self.assertEqual(route.candidate,'other')
        def read(cues=q):return live_read(b,'s',cues,'object',route,categories=('topology',),parameters=('duration',))
        f=read();self.assertEqual(f.identity,'target');self.assertFalse(f.checked_shortlist_hit);self.assertEqual(f.parameters[0].interval,(15.,15.));self.assertFalse(f.execution_permitted)
        base=base_from_frame(f);self.assertTrue(base.known[0,INDEX['hub']]);self.assertEqual(base.values[0,INDEX['hub']],1.);self.assertFalse(base.known[1:].any())
        rec(t,'a',1,[('duration',25,'ms')],cats=[('hub',False)],prior=0);z=read();self.assertEqual(z.parameters[0].status,'conflict');self.assertFalse(base_from_frame(z).known[0,INDEX['hub']]);self.assertIsNone(read((Cue('agent','other',q[0].witnesses,q[0].query_id),)).identity)

class PackedStore(unittest.TestCase):
    def test_variable_width_roundtrip_and_base_topology(self):
        from .packed import Store
        r=np.random.default_rng(8311);a=r.uniform(-1,1,(8,64));b=a.copy();b[0]+=.01;b=np.clip(b,-1,1)
        s=state(a,'a');t=state(b,'b');np.testing.assert_allclose(np.linalg.norm(s.lift(64)[0]-t.lift(64)[0]),np.linalg.norm(s.lift(512)[0]-t.lift(512)[0]),rtol=1e-6)
        q=s.narrow(256);p0=fit('simple',[('g1',q),('g2',q)]);p1=fit('complex',[('g1',t),('g2',t)])
        store=Store([p0,p1]);self.assertEqual(store.stats()['widths'],{'256':1,'512':1});self.assertEqual(store.stats()['bytes_avoided'],1568)
        restored=Store.from_bytes(store.to_bytes());self.assertEqual(restored.to_bytes(),store.to_bytes());self.assertEqual(len(store.to_bytes()),store.stats()['serialized_bytes'])
        with self.assertRaises(ValueError):Store.from_bytes(store.to_bytes()+b'x')
        for before,after in zip((p0,p1),restored.restore()):
            self.assertEqual(before.state.sha,after.state.sha);np.testing.assert_array_equal(before.support,after.support)
        # Preserve evidence support for a fine observation below threshold.
        p2=fit('under_threshold',[('g1',s),('g2',q)])
        self.assertFalse(p2.state.known[4:].any());self.assertEqual(Store([p2]).rows[0].width,512)

if __name__=='__main__':unittest.main()

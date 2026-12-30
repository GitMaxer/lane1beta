"""Research-grade unit/invariant checks, detached except 64D boundary math."""
import dataclasses
import unittest
import copy
import numpy as np
from typed_geometry import Observation, Span, AField, BField, TypedAtlas64, Layout, NATIVE_DIM, VARIANTS

def make(source='s0',rev=0,ident='cat',number='0',label='red',present=True,
         has_a=True,has_b=True,role='giver',ctx='garden',path=('go','see'),
         low=-1.,high=1.):
    parts=[ident]
    spans={}
    def append(key,value):
        parts.append(value)
        b=' '.join(parts).encode('utf-8')
        z=value.encode('utf-8')
        spans[key]=Span(len(b)-len(z),len(b))
    if has_a:append('a',number)
    if has_b:append('b',label if present else '!'+label)
    if role is not None:append('role',role)
    if ctx is not None:append('ctx',ctx)
    for i,x in enumerate(path):append(i,x)
    raw=' '.join(parts).encode('utf-8')
    return Observation(source,rev,raw,Span(0,len(ident.encode('utf-8'))),
                       (AField('length',spans['a'],low,high,'unit'),)if has_a else (),
                       (BField('color',label,present,spans['b']),)if has_b else (),
                       spans.get('role'),(spans['ctx'],)if ctx is not None else (),
                       tuple(spans[i]for i in range(len(path))))


def coherent_atlas(seed=33):
    model=TypedAtlas64(seed=seed,min_fit_groups=6,min_cal_groups=4,min_cal_gain=.05)
    for split,count in [('fit',24),('cal',12)]:
        for i in range(count):
            sign=i%2
            model.observe(make(f'{split}{i}',ident=f'{split}-identity-{i}',number='.8'if sign else '-.8',
                               label='blue'if sign else'red',role='donor'if sign else'receiver',
                               ctx='home'if sign else 'work',path=('go','return')if sign else('return','go')),split)
    model.fit()
    return model


class TypedGeometry(unittest.TestCase):
    def test_layout_default_and_variable(self):
        self.assertEqual(NATIVE_DIM,64)
        self.assertEqual(sum(vars(Layout()).values()),64)
        with self.assertRaises(ValueError):Layout(identity=30)
        layout=Layout(identity=24,a=8,b=9,role=7,context=8,path=8)
        m=TypedAtlas64(layout=layout);m.fit()
        r=m.encode(make(),variant='fixed')
        self.assertEqual(r.vector.shape,(64,))
        self.assertEqual(r.block('identity').end,24)

    def test_identity_exact_all_variants_roles(self):
        m=coherent_atlas()
        a=make('q',ident='cat',role='agent')
        b=make('r',ident='cat',role='patient',ctx='elsewhere')
        expected=m.encode(a,variant='fixed').typed[:20]
        for mode in VARIANTS:
            for x in (a,b):
                self.assertTrue(np.array_equal(m.encode(x,variant=mode).typed[:20],expected))
        self.assertNotEqual(m.encode(a,variant='fixed').block('role').sha,m.encode(b,variant='fixed').block('role').sha)

    def test_source_id_never_feature(self):
        m=coherent_atlas()
        a=make('s1');b=dataclasses.replace(a,source_id='s2',revision=999)
        self.assertTrue(np.array_equal(m.encode(a).typed,m.encode(b).typed))
        self.assertNotEqual(m.encode(a).digest,m.encode(b).digest)

    def test_raw_identity_not_guessed_alias(self):
        m=TypedAtlas64();m.fit()
        a=m.encode(make(ident='Carl'),variant='fixed')
        b=m.encode(make(ident='Carla'),variant='fixed')
        self.assertNotEqual(a.identity_sha,b.identity_sha)
        self.assertNotEqual(a.block('identity').sha,b.block('identity').sha)

    def test_a_zero_unknown_and_value(self):
        m=TypedAtlas64();m.fit()
        a=m.encode(make(number='0'),variant='fixed')
        b=m.encode(make(has_a=False),variant='fixed')
        c=m.encode(make(number='+0.75'),variant='fixed')
        self.assertGreater(a.block('a').norm,0)
        self.assertEqual(b.block('a').norm,0)
        self.assertNotEqual(a.block('a').sha,c.block('a').sha)
        self.assertEqual(a.block('a').observed_count,1)
        self.assertEqual(b.block('a').observed_count,0)

    def test_a_conflict_and_schema(self):
        # Distinct witnessed values on same typed axis retained as conflict.
        raw=b'cat 0 1'
        o=Observation('s',0,raw,Span(0,3),
                      (AField('a',Span(4,5),-1.,1.),AField('a',Span(6,7),-1.,1.)))
        m=TypedAtlas64();m.fit()
        r=m.encode(o,variant='fixed')
        self.assertIn(('A','a','conflict'),r.property_states)
        self.assertEqual(r.block('a').observed_count,1)
        mismatched=dataclasses.replace(o,a=(o.a[0],dataclasses.replace(o.a[1],unit='kg')))
        with self.assertRaises(ValueError):m.encode(mismatched,variant='fixed')

    def test_derived_measurements_exact(self):
        raw=b'cat in garden'
        a=AField('position',Span(7,13),0.,1.,kind='span_position')
        self.assertEqual(a.measured(raw)[0],7/13)
        b=AField('length',Span(7,13),0.,10.,kind='span_length')
        self.assertEqual(b.measured(raw)[0],6.)

    def test_b_present_absence_unknown_conflict_distinct(self):
        m=TypedAtlas64();m.fit()
        present=m.encode(make(),variant='fixed')
        absent=m.encode(make(present=False),variant='fixed')
        unknown=m.encode(make(has_b=False),variant='fixed')
        raw=b'cat red !red'
        conflict=m.encode(Observation('x',0,raw,Span(0,3),b=(BField('color','red',True,Span(4,7)),BField('color','red',False,Span(8,12)))),variant='fixed')
        hs={r.block('b').sha for r in (present,absent,unknown,conflict)}
        self.assertEqual(len(hs),4)
        self.assertEqual(conflict.property_states,(('B','color:red','conflict'),))
        self.assertEqual(unknown.block('b').observed_count,0)

    def test_multilabel_b(self):
        raw=b'cat red soft'
        o=Observation('x',0,raw,Span(0,3),b=(BField('kind','red',True,Span(4,7)),BField('kind','soft',True,Span(8,12))))
        m=TypedAtlas64();m.fit()
        r=m.encode(o,variant='fixed')
        self.assertEqual(r.block('b').observed_count,2)

    def test_invalid_claims(self):
        m=TypedAtlas64();m.fit()
        a=make()
        invalids=[dataclasses.replace(a,b=(dataclasses.replace(a.b[0],label='injected'),)),
                  dataclasses.replace(a,a=(dataclasses.replace(a.a[0],span=a.identity),)),
                  dataclasses.replace(a,identity=Span(-1,3)),
                  dataclasses.replace(a,raw=b'\xff'),
                  dataclasses.replace(a,raw=b'cat',identity=Span(0,3))]
        for o in invalids:
            with self.assertRaises(ValueError):m.encode(o,variant='fixed')
        # No external answer/target token inputs accepted.
        with self.assertRaises(TypeError):Observation('s',0,b'cat',Span(0,3),target_token_id=1)

    def test_utf8_identity_span(self):
        v=make(ident='élan')
        m=TypedAtlas64();m.fit()
        self.assertEqual(m.encode(v,variant='fixed').vector.shape,(64,))
        with self.assertRaises(ValueError):m.encode(dataclasses.replace(v,identity=Span(1,4)),variant='fixed')

    def test_path_order_not_bag(self):
        m=TypedAtlas64();m.fit()
        a=make(path=('go','see'));b=make(path=('see','go'))
        self.assertNotEqual(m.encode(a,variant='fixed').block('path').sha,m.encode(b,variant='fixed').block('path').sha)
        with self.assertRaises(ValueError):m.encode(dataclasses.replace(a,path=a.path[::-1]),variant='fixed')

    def test_fit_cal_source_disjoint_revision(self):
        m=TypedAtlas64()
        a=make('s',ident='cat')
        self.assertTrue(m.observe(a,'fit'))
        self.assertFalse(m.observe(a,'fit'))
        with self.assertRaises(ValueError):m.observe(a,'cal')
        with self.assertRaises(ValueError):m.observe(a,'heldout')
        with self.assertRaises(ValueError):m.observe(make('s',ident='dog'),'fit')
        self.assertTrue(m.observe(make('s',rev=1,ident='dog'),'fit'))
        self.assertEqual(m.summary()['fit_rows'],1)
        self.assertEqual(m.summary()['revisions_recorded'],1)
        self.assertFalse(m.encode(a,variant='fixed').identity_known)
        with self.assertRaises(ValueError):m.observe(a,'fit')

    def test_multirow_source_group_weighting(self):
        raw=b'cat dog 0'
        a=Observation('s',0,raw,Span(0,3))
        b=Observation('s',0,raw,Span(4,7))
        m=TypedAtlas64()
        m.observe(a,'fit');m.observe(b,'fit');m.observe(a,'fit')
        self.assertEqual(m.summary()['fit_sources'],1)
        self.assertEqual(m.summary()['fit_rows'],2)
        m.revoke('s',0)
        self.assertEqual(m.summary()['fit_rows'],0)
        self.assertFalse(m.encode(a,variant='fixed').identity_known)
        with self.assertRaises(ValueError):m.observe(a,'fit')

    def test_revision_invalidates_calibrated_model(self):
        m=coherent_atlas()
        self.assertTrue(m.summary()['fitted'])
        s=make('new',rev=0,number='0',label='red')
        m.observe(s,'fit')
        with self.assertRaises(ValueError):m.encode(s)
        m.fit()
        self.assertTrue(m.summary()['fitted'])
        with self.assertRaises(ValueError):m.observe(make('x',number='0',low=-2.,high=2.),'fit')

    def test_caps(self):
        m=TypedAtlas64(max_sources=1,max_rows=1,max_revisions=1)
        m.observe(make('s'))
        with self.assertRaises(ValueError):m.observe(make('t'))
        m.observe(make('s',rev=1))
        with self.assertRaises(ValueError):m.observe(make('s',rev=2))
        self.assertEqual(m.summary()['fit_rows'],1)

    def test_unknown_doesnt_invent_category(self):
        m=coherent_atlas()
        a=make('new',has_a=False,has_b=False)
        r=m.encode(a)
        self.assertEqual(r.block('a').norm,0.)
        self.assertEqual(r.block('b').norm,0.)
        self.assertEqual(r.block('a').predicted_norm,0.)
        self.assertEqual(r.block('b').predicted_norm,0.)

    def test_sparse_qualified_and_budget(self):
        m=coherent_atlas()
        s=m.summary()
        self.assertGreater(s['parameters']['adaptive'],0)
        self.assertLessEqual(s['parameters']['dense_matched'],s['parameters']['adaptive'])
        self.assertLessEqual(s['parameters']['adaptive'],m.max_coefficients)
        self.assertTrue(all(b['dest']!='identity' and b['cal_gain']>=m.min_cal_gain for b in s['bridges']if b['active']))
        r=m.encode(make(number='.8',label='blue'))
        fixed=m.encode(make(number='.8',label='blue'),variant='fixed')
        self.assertNotEqual(r.digest,fixed.digest)
        self.assertTrue(np.array_equal(r.typed[:20],fixed.typed[:20]))
        self.assertTrue(any(x.predicted_norm>0 for x in r.blocks))

    def test_zero_budget_refuses_cross(self):
        m=TypedAtlas64(max_coefficients=0,min_fit_groups=2,min_cal_groups=2)
        for split in ('fit','cal'):
            for i in range(8):
                m.observe(make(split+str(i),number='.8'if i%2 else'-.8',label='red'if i%2 else'blue'),split)
        m.fit()
        self.assertEqual(m.summary()['parameters']['adaptive'],0)
        self.assertEqual(m.summary()['parameters']['dense_matched'],0)
        self.assertTrue(np.array_equal(m.encode(make()).typed,m.encode(make(),variant='fixed').typed))

    def test_insufficient_groups_not_qualified(self):
        m=TypedAtlas64(min_fit_groups=4,min_cal_groups=4)
        m.observe(make('x'),'fit');m.observe(make('y'),'cal');m.fit()
        self.assertEqual(m.summary()['parameters']['adaptive'],0)
        self.assertEqual(m.summary()['parameters']['dense'],0)

    def test_snapshot_verified_readonly(self):
        m=coherent_atlas()
        s=m.bridge_snapshot()
        self.assertTrue(m.verify_bridge_snapshot(s))
        self.assertFalse(s['execution_permitted'])
        forged=copy.deepcopy(s)
        forged['maps'][0]['matrices'][0]['sha256']='forged'
        self.assertFalse(m.verify_bridge_snapshot(forged))
        r=m.encode(make())
        with self.assertRaises(ValueError):r.vector[0]=7
        with self.assertRaises(ValueError):r.vector.flags.writeable=True
        before=m.bridge_snapshot()
        m.encode(make('new-source',role='other'))
        self.assertEqual(before,m.bridge_snapshot())

    def test_stock_exact_native_and_zero_no_injection(self):
        m=coherent_atlas()
        x=np.linspace(-1,1,64,dtype=np.float32)
        r=m.encode(make(),base_query=x,variant='stock')
        self.assertEqual(r.vector_bytes,x.tobytes())
        zero=np.zeros_like(x)
        for mode in VARIANTS:
            w=m.encode(make(),base_query=zero,variant=mode)
            self.assertEqual(w.vector_bytes,zero.tobytes())
            self.assertEqual(w.angle,0.)

    def test_norm_angle_matched_sham(self):
        m=coherent_atlas()
        x=np.random.default_rng(42).normal(size=64).astype(np.float32)
        a=m.encode(make(),base_query=x);b=m.encode(make(),base_query=x,variant='sham')
        self.assertAlmostEqual(a.angle,b.angle,places=6)
        self.assertAlmostEqual(a.angle,m.angle,places=6)
        self.assertAlmostEqual(a.norm,b.norm,places=6)
        self.assertFalse(np.array_equal(a.vector,b.vector))
        self.assertTrue(np.array_equal(a.typed[:20],b.typed[:20]))

    def test_no_residual_no_injection(self):
        m=TypedAtlas64();m.fit()
        o=Observation('s',0,b'cat',Span(0,3))
        x=np.random.default_rng(42).normal(size=64).astype(np.float32)
        for mode in VARIANTS:
            r=m.encode(o,base_query=x,variant=mode)
            self.assertEqual(r.angle,0.)
            self.assertEqual(r.vector_bytes,x.tobytes())

    def test_native_base_rejects_bad_shape_dtype(self):
        m=TypedAtlas64();m.fit()
        for x in (np.ones(63,np.float32),np.ones(64,np.float64),np.full(64,np.nan,np.float32)):
            with self.assertRaises(ValueError):m.encode(make(),base_query=x)

    def test_a_b_only_keep_anchor(self):
        m=coherent_atlas()
        a=m.encode(make(),variant='a_only');b=m.encode(make(),variant='b_only')
        self.assertTrue(np.array_equal(a.typed[:20],b.typed[:20]))
        for r,n in ((a,'a'),(b,'b')):
            for block in r.blocks:
                if block.name not in ('identity',n):self.assertEqual(block.norm,0.)

if __name__=='__main__':unittest.main(verbosity=2)

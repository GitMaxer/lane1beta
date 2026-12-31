import unittest
from hashlib import sha256
import json
import numpy as np
from .corpus_context_bank import Packet,PackedPacket,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .projection_basis_archive import seal as seal_v1,restore as restore_v1
from .projection_basis_archive_v2 import seal,restore,upgrade_v1,fit_content_pins
from .typed_source_journal import canonical
from .independent_projection_charts import IndependentProjectionCharts
from .projection_chart_repair import prepare_repair

def make(seed=387):
    g=np.random.default_rng(seed);n=24;keys=g.normal(size=(n,64))
    ref=[Packet.observe('reference',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75)
    def obs(key):return [Packet.observe(f'{key}{i}',[g.integers(0,n,160)])for i in range(3)]
    f,s,b=map(obs,('fit','support','peer'))
    basis=ObservedProjectionBasis(p,f,width=8,seed=seed,shift=0.)
    return keys,ref,p,f,s,b,basis

def kwargs(basis,fit):
    pins={x.source:x.pin for x in fit}
    return dict(expected_owner=basis.pin(),expected_prior=basis._prior_pin,expected_fit_pins=pins,expected_fit_content=fit_content_pins(fit,expected_fit_pins=pins))

class TestProjectionArchiveV2(unittest.TestCase):
    def test_exact_v2_and_legacy_migration(self):
        for seed in (387101,387111,387121):
            with self.subTest(seed=seed):
                keys,ref,p,f,s,_,basis=make(seed);kw=kwargs(basis,f)
                old,oh=seal_v1(basis,expected_owner=basis.pin());blob,h=seal(basis,expected_owner=basis.pin())
                self.assertEqual(upgrade_v1(old,expected_archive=oh,original_fit_packets=iter(f),**{k:v for k,v in kw.items()if k!='expected_fit_content'}),(blob,h))
                r=restore(blob,expected_archive=h,**kw);self.assertEqual(seal(r,expected_owner=r.pin()),(blob,h));self.assertEqual(seal_v1(r,expected_owner=r.pin()),(old,oh))
                a=ContextBank(keys,basis.matrix(expected_pin=basis.pin()),ref,s,shift=0.)
                b=ContextBank(keys,r.matrix(expected_pin=r.pin()),ref,s,shift=0.)
                self.assertEqual(a.pin(),b.pin());la=ProjectionQualifiedContext(basis,a,expected_basis=basis.pin(),expected_bank=a.pin());lb=ProjectionQualifiedContext(r,b,expected_basis=r.pin(),expected_bank=b.pin())
                count=0
                for k in keys:
                    x=la.read(k,expected_basis=basis.pin(),expected_bank=a.pin());y=lb.read(k,expected_basis=r.pin(),expected_bank=b.pin())
                    self.assertEqual(x is None,y is None)
                    if x is not None:self.assertEqual(x[0],y[0]);self.assertTrue(np.array_equal(x[1],y[1]));count+=1
                self.assertGreater(count,0)
                alias=PackedPacket.observe('renamed-fit',f[0].rows);bad=ContextBank(keys,r.matrix(expected_pin=r.pin()),ref,[alias,*s[1:]],shift=0.)
                with self.assertRaises(ValueError):ProjectionQualifiedContext(r,bad,expected_basis=r.pin(),expected_bank=bad.pin())
                q=r.withdraw(f[0].source,expected_pin=r.pin(),expected_source=f[0].pin);blocked,bh=seal(r,expected_owner=q);rr=restore(blocked,expected_archive=bh,**(kw|{'expected_owner':q}));self.assertIsNone(rr.matrix(expected_pin=q));self.assertEqual(seal(rr,expected_owner=q),(blocked,bh))
                with self.assertRaises(ValueError):restore(blob,expected_archive=h,**(kw|{'expected_owner':q}))
    def test_independent_content_tamper_and_incomplete_migration(self):
        _,_,_,f,_,_,b=make();kw=kwargs(b,f);blob,h=seal(b,expected_owner=b.pin());old,oh=seal_v1(b,expected_owner=b.pin())
        legacy=restore_v1(old,expected_archive=oh,**{k:v for k,v in kw.items()if k!='expected_fit_content'})
        with self.assertRaises(ValueError):seal(legacy,expected_owner=legacy.pin())
        for packets in (f[:-1],[*f, f[0]],[Packet.observe('renamed',f[0].rows),*f[1:]]):
            with self.assertRaises(ValueError):upgrade_v1(old,expected_archive=oh,original_fit_packets=packets,**{k:v for k,v in kw.items()if k!='expected_fit_content'})
        n=int.from_bytes(blob[:4],'little');d=json.loads(blob[4:4+n]);d['content_pins'][0][1]='a'*64;raw=canonical(d);bad=len(raw).to_bytes(4,'little')+raw+blob[4+n:]
        with self.assertRaises(ValueError):restore(bad,expected_archive=sha256(bad).hexdigest(),**kw)
        with self.assertRaises(ValueError):restore(blob,expected_archive=h,**(kw|{'expected_fit_content':{}}))
    def test_chart_repair_refuses_retired_content_under_new_name(self):
        keys,ref,p,f,s,peer,basis=make();other=ObservedProjectionBasis(p,peer,width=8,seed=388,shift=0.)
        def bank(b):return ContextBank(keys,b.matrix(expected_pin=b.pin()),ref,s,shift=0.)
        a=bank(basis);b=bank(other);charts=IndependentProjectionCharts([('a',basis,a),('b',other,b)])
        basis.withdraw(f[0].source,expected_pin=basis.pin(),expected_source=f[0].pin);old=charts.pin()
        alias=PackedPacket.observe('new-name',f[0].rows);bad=ObservedProjectionBasis(p,[*f[1:],alias],width=8,seed=387,shift=0.);bad_bank=bank(bad)
        retained={x.source:x.pin for x in f[1:]}
        with self.assertRaises(ValueError):prepare_repair(charts,'a',bad,bad_bank,expected_current=old,expected_retained=retained,expected_new={alias.source:alias.pin})
        self.assertEqual(charts.pin(),old)
        good=ObservedProjectionBasis(p,f[1:],width=8,seed=387,shift=0.);good_bank=bank(good)
        out=prepare_repair(charts,'a',good,good_bank,expected_current=old,expected_retained=retained,expected_new={})
        self.assertNotEqual(out.pin(),old)
        for k in keys:
            x=charts.read(k,expected_pin=old);y=out.read(k,expected_pin=out.pin())
            self.assertEqual(x.components[1].receipt,y.components[1].receipt)
            if x.components[1].field is not None:self.assertTrue(np.array_equal(x.components[1].field,y.components[1].field))

"""Wave18 detached boundary regressions, no native activation or external corpus."""
import unittest
import numpy as np
from .typed_semantic_microzone import RelationSource,RelationAtlas
from .independent_evidence_owner import EvidencePacket,IndependentEvidenceOwner
from .corpus_context_bank import Packet,PackedPacket,ContextBank,contribution,packet_content_pin
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .independent_projection_charts import IndependentProjectionCharts
from .source_calibrated_spectral_scale import SourceCalibratedSpectralScale,ScaledProjectionLease
from .packed_context_projection import PackedBipolarProjection

class Wave18OrangeGuards(unittest.TestCase):
    def test_single_pass_observations_do_not_erase_edges_or_claims(self):
        edges=[('r','t'),('r','u')]
        expected=RelationSource.observe('s','a'*64,edges)
        self.assertEqual(RelationSource.observe('s','a'*64,(x for x in edges)),expected)
        claims=[('r','t',1),('r','u',-1)]
        expected=EvidencePacket.observe('s1','g1','s','a'*64,claims)
        self.assertEqual(EvidencePacket.observe('s1','g1','s','a'*64,(x for x in claims)),expected)
        with self.assertRaises(ValueError):RelationSource.observe('s','x'*64,edges)
        with self.assertRaises(ValueError):EvidencePacket.observe('s1','g1','s','x'*64,claims)
        with self.assertRaises(ValueError):RelationSource.observe('s','a'*64,['rt'])
        with self.assertRaises(ValueError):EvidencePacket.observe('s1','g1','s','a'*64,[('r','t',True)])

    def test_atlas_inventory_and_vote_policy_cannot_mutate_under_pin(self):
        ids=['s','t','u'];roles=['r:+','r:-'];a=RelationAtlas(ids,roles,22,1024);pin=a.pin
        ids[0]='foreign';roles[0]='foreign'
        self.assertEqual(a.ids,('s','t','u'));self.assertEqual(a.pin,pin)
        with self.assertRaises(TypeError):a.index['s']=1
        with self.assertRaises(AttributeError):a.pin='b'*64
        with self.assertRaises(AttributeError):a.ids=('t','s','u')
        o=IndependentEvidenceOwner(a,[EvidencePacket.observe('a','g1','s','a'*64,[('r','t',1)])],min_groups=2);p=o.pin()
        self.assertEqual(o.query('s','r','t',expected_pin=p).status,'insufficient')
        with self.assertRaises(AttributeError):o.min_groups=1
        self.assertEqual(o.query('s','r','t',expected_pin=p).status,'insufficient');self.assertEqual(o.pin(),p)

    def make_fit(self):
        rng=np.random.default_rng(42);n=24;keys=rng.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75)
        def obs(key):return [Packet.observe(f'{key}{i}',[rng.integers(0,n,120)])for i in range(3)]
        f,a,b,s=map(obs,('fit','calA','calB','support'));basis=ObservedProjectionBasis(p,f,width=8,seed=42,shift=0.)
        return keys,ref,p,f,a,b,s,basis

    def test_CAL_name_alias_cannot_reuse_FIT_or_other_CAL(self):
        keys,ref,p,f,a,b,s,basis=self.make_fit();bp=basis.pin()
        alias=PackedPacket.observe('different-source',f[0].rows)
        self.assertEqual(packet_content_pin(alias),packet_content_pin(f[0]));self.assertNotEqual(alias.pin,f[0].pin)
        with self.assertRaises(ValueError):ObservedProjectionBasis(p,[*f,alias],width=8,seed=42,shift=0.)
        with self.assertRaises(ValueError):SourceCalibratedSpectralScale(basis,p,[alias,*a[1:]],b,expected_basis=bp)
        cal_alias=Packet.observe('different-cal',a[0].rows)
        with self.assertRaises(ValueError):SourceCalibratedSpectralScale(basis,p,a,[cal_alias,*b[1:]],expected_basis=bp)
        with self.assertRaises(AttributeError):basis.policy=('unbound',)

    def test_CAL_name_alias_support_is_refused_without_changing_base(self):
        keys,ref,p,f,a,b,s,basis=self.make_fit();bp=basis.pin();scale=SourceCalibratedSpectralScale(basis,p,a,b,expected_basis=bp);sp=scale.pin()
        alias=PackedPacket.observe('support-alias',a[0].rows)
        bank=ContextBank(keys,basis.matrix(expected_pin=bp),ref,[alias,*s[1:]],shift=0.);mp=bank.pin()
        self.assertIsNotNone(bank.admit(keys[1],expected_pin=mp))
        with self.assertRaises(ValueError):ScaledProjectionLease(scale,bank,expected_scale=sp,expected_bank=mp)
        self.assertEqual(bank.pin(),mp);self.assertEqual(scale.pin(),sp)

    def test_fresh_fit_name_alias_cannot_be_support_or_independent_chart(self):
        keys,ref,p,f,a,b,s,basis=self.make_fit();bp=basis.pin()
        alias=PackedPacket.observe('support-alias',f[0].rows)
        bank=ContextBank(keys,basis.matrix(expected_pin=bp),ref,[alias,*s[1:]],shift=0.)
        with self.assertRaises(ValueError):ProjectionQualifiedContext(basis,bank,expected_basis=bp,expected_bank=bank.pin())
        second=ObservedProjectionBasis(p,[Packet.observe('renamed-fit',f[0].rows),*a[1:]],width=8,seed=43,shift=0.)
        first_bank=ContextBank(keys,basis.matrix(expected_pin=bp),ref,s,shift=0.)
        second_bank=ContextBank(keys,second.matrix(expected_pin=second.pin()),ref,s,shift=0.)
        with self.assertRaises(ValueError):IndependentProjectionCharts([('a',basis,first_bank),('b',second,second_bank)])

    def test_content_receipts_follow_atomic_local_mutation_and_archive(self):
        from .corpus_source_archive import export_source_archive,restore_source_archive
        from .fast_knowledge_fork import _corpus
        keys=np.eye(64)[:5];proj=np.eye(5);fit=Packet.observe('fit',[[0,1,2,3,4,0,1,2]]);a=Packet.observe('a',[[0,1,0,2]]);b=Packet.observe('b',[[0,2,3,2]])
        bank=ContextBank(keys,proj,[fit],[a],min_sources=1,radius=1)
        pin=bank.add(b,expected_pin=bank.pin());self.assertEqual(bank._content_pins,{x.source:packet_content_pin(x)for x in (fit,a,b)})
        c=PackedPacket.observe('c',[[1,4,2,4]]);pin=bank.replace('b',c,expected_pin=pin,expected_old=b.pin)
        pin=bank.revoke('a',expected_pin=pin)
        expected={x.source:packet_content_pin(x)for x in (fit,c)}
        self.assertEqual(bank._content_pins,expected)
        blob,h=export_source_archive(bank,expected_pin=pin);r=restore_source_archive(blob,keys,proj,expected_archive=h,expected_owner=pin)
        self.assertEqual(r._content_pins,expected);self.assertEqual(r.pin(),pin)
        q=_corpus(bank);self.assertEqual(q._content_pins,expected);self.assertIsNot(q._content_pins,bank._content_pins)

    def test_overflowed_cue_and_packed_negative_row_are_refused(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];support=[Packet.observe('a',[[0,1,0,2]])]
        bank=ContextBank(keys,proj,fit,support,min_sources=1,min_cos=0.,min_margin=.1,radius=1);p=bank.pin()
        with np.errstate(over='ignore'):
            self.assertIsNone(bank.admit(np.full(64,1e308),expected_pin=p))
            with self.assertRaises(ValueError):ContextBank(np.full((5,64),1e308),proj,fit,support,radius=1)
        pack=PackedBipolarProjection.observe(np.ones((5,9)));self.assertTrue(pack.valid())
        for bad in ([-1],[5],[True],np.array([[1]]),slice(-1,4),slice(0,6)):
            with self.assertRaises(ValueError):pack.decode_rows(bad)
        self.assertTrue(np.array_equal(pack.decode_rows([0,4]),np.ones((2,9))))

if __name__=='__main__':unittest.main()

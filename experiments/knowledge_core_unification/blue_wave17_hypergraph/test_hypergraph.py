import unittest
from dataclasses import replace
import numpy as np
from .benchmark import fixture,FACETS
from .hypergraph import fit,predict,conditional_joint,observations,refresh_fixed
from ..hkb.bound_world import HOME,paired,ROLES,read_packet
from ..hkb.body import KnowledgeBody
from ..hkb.joint import factual
from ..hkb.contract import Query
from ..hkb.contract import decode
from ..global_merge.experience_core import ExperienceCore

class HypergraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.order=fixture(11003,'parity',72,36,36)
        cls.model,cls.models,cls.cal=fit(cls.owner,cls.fq,cls.cq,FACETS)
        cls.row=observations(cls.held,cls.hq,FACETS,'validate')[0];cls.location=cls.row.location
    def test_pure_parity_acquired(self):
        self.assertEqual(self.model.method,'hypergraph');self.assertEqual(self.model.parameters,52)
        self.assertEqual(self.cal['pairwise']['partition'],tuple((i,) for i in range(6)))
        rows=observations(self.held,self.hq,FACETS,'validate')
        for row in rows:
            for i,f in enumerate(FACETS):
                cue={j:v for j,v in zip(FACETS,row.labels) if j!=f}
                st,r=predict(self.owner,self.model,cue,location=row.location)
                self.assertEqual(st,'inferred_candidate_only');self.assertEqual(np.argmax(r[f]),row.labels[i])
    def test_full_joint_not_marginal_product(self):
        axes=tuple(FACETS[i] for i in self.order[:3]);s,j=conditional_joint(self.owner,self.model,{},axes,location=self.location)
        self.assertEqual(s,'inferred_candidate_only');self.assertEqual(j.shape,(3,3,3));self.assertAlmostEqual(j.sum(),1.)
        parity=sum(j[a,b,(a+b)%3] for a in range(3) for b in range(3));self.assertGreater(parity,.98)
        _,backwards=conditional_joint(self.owner,self.model,{},axes[::-1],location=self.location)
        np.testing.assert_allclose(backwards,j.transpose(2,1,0),rtol=0,atol=1e-14)
        _,m=predict(self.owner,self.model,{},location=self.location)
        for i,k in enumerate(axes):np.testing.assert_allclose(j.sum(axis=tuple(z for z in range(3) if z!=i)),m[k],rtol=0,atol=1e-14)
    def test_invalid_queries_and_forged_model(self):
        with self.assertRaises(ValueError):fit(self.owner,self.fq,self.fq,FACETS)
        with self.assertRaises(ValueError):observations(self.owner,self.fq+(self.fq[0],),FACETS,'fit')
        forged=replace(self.model,blocks=self.models['independent'].blocks)
        self.assertEqual(predict(self.owner,forged,{},location=self.location)[0],'stale')
        self.assertEqual(predict(self.owner,self.model,{},location=('foreign',*self.location[1:]))[0],'wrong_scope')
        with self.assertRaises(ValueError):predict(self.owner,self.model,{FACETS[0]:True},location=self.location)
    def test_source_revision_and_revoke_stale_no_fact_mutation(self):
        clone=ExperienceCore.restore(self.owner.snapshot());q=self.fq[0];r=observations(clone,(q,),FACETS,'fit')[0]
        pin=r.pins[0];before=self.owner.digest();clone.revise(revocations=(pin,),expected_digest=clone.digest())
        self.assertEqual(predict(clone,self.model,{},location=self.location)[0],'stale')
        with self.assertRaises(ValueError):observations(clone,(q,),FACETS,'fit')
        self.assertEqual(self.owner.digest(),before)
    def test_fixed_geometry_current_counts_revision(self):
        clone=ExperienceCore.restore(self.owner.snapshot());q=self.fq[0];r=observations(clone,(q,),FACETS,'fit')[0]
        _,body=clone.views();labels=list(r.labels);a,b,c=self.order[:3];labels[a]=(labels[a]+1)%3;labels[c]=(labels[a]+labels[b])%3
        state={f:tuple(float(j==int(v)) for j in range(3)) for f,v in zip(FACETS,labels)}
        packets=[]
        for p in r.pins:
            old=body._active[p[0]][1];packets.append(paired(old.event,old.group,'fit',old.left,old.predicate,old.right,{},state,revision=1))
        clone.revise(tuple(packets),expected_digest=clone.digest());new=refresh_fixed(clone,self.model,self.fq,self.cq)
        self.assertEqual(self.model.structure_digest,new.structure_digest);self.assertNotEqual(self.model.source_digest,new.source_digest)
        self.assertEqual(sum(a.counts!=b.counts for a,b in zip(self.model.blocks,new.blocks)),1)
        for old,next in zip(self.model.blocks,new.blocks):self.assertIn(sum(abs(x-y) for x,y in zip(old.counts,next.counts)),(0,2))
        self.assertEqual(predict(clone,self.model,{},location=self.location)[0],'stale')
        self.assertEqual(predict(clone,new,{},location=self.location)[0],'inferred_candidate_only')
        self.assertEqual(predict(self.owner,self.model,{},location=self.location)[0],'inferred_candidate_only')
    def test_marginal_only_sources_do_not_license_joint(self):
        b=KnowledgeBody('joint-guard',['person','sensor'],{'sense':ROLES})
        for f in FACETS:
            for k in ('a','b'):
                b.write(paired('partial','g-'+str(f)+'-'+k,'fit','person','sense','sensor',{}, {f:(1.,0.,0.)}))
        c=ExperienceCore(b,'joint-source',scope=HOME[0]);q=read_packet('person')
        f=factual(b,Query.parse(q));self.assertEqual(f.evidence.status,'observed');self.assertEqual(len(f.paired.rows),len(FACETS))
        with self.assertRaisesRegex(ValueError,'joint co-witness'):observations(c,(q,),FACETS,'fit')
    def test_incomplete_or_contradictory_evidence_fails(self):
        clone=ExperienceCore.restore(self.owner.snapshot());q=self.fq[0];r=observations(clone,(q,),FACETS,'fit')[0];pin=r.pins[0]
        _,body=clone.views();old=body._active[pin[0]][1];state={f:tuple(float(j==((v+1)%3)) for j in range(3)) for f,v in zip(FACETS,r.labels)}
        clone.revise((paired(old.event,old.group,'fit',old.left,old.predicate,old.right,{},state,revision=1),),expected_digest=clone.digest())
        with self.assertRaises(ValueError):observations(clone,(q,),FACETS,'fit')

if __name__=='__main__':unittest.main()

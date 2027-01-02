"""Equal budget joint/fusion, independent grouped fitting, exact HKB proof."""
from dataclasses import replace
import unittest
import numpy as np
from .multichart_acquisition import fit_multichart
from .multichart_hkb import MultiAnchor,MultiQuery,acquire_multichart_hkb,project_multichart_batch_current
from .cross_space import RegionSpec,extract
from .test_cross_space import packet,witness
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS


def fixture(seed=41,width=4,nfit=30,ncal=6,nheld=12,shared=False,mode="complementary",cal_cluster=1):
    rng=np.random.default_rng(seed);n=nfit+ncal+nheld;a=rng.uniform(-.085,.085,(n,width));b=rng.uniform(-.085,.085,(n,width))
    if mode=="redundant":b=a+rng.normal(0,.002,(n,width))
    ra=np.linalg.qr(rng.normal(size=(width,width)))[0];rb=np.linalg.qr(rng.normal(size=(width,width)))[0]
    y=.60*a@ra+.60*b@rb+rng.normal(0,.0005,(n,width));labels=tuple(LABELS[:width//2]);contexts=('sourceA','sourceB','target');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)))
    body=KnowledgeBody(f'multichart-{seed}',ids,{'loc':('observer','object')});specs=[]
    for ctx,x in zip(contexts,(a,b,y),strict=True):
        p=[]
        for i,k in enumerate(entities):
            left=f'{ctx}:{i}';group=i//3 if i<nfit else (nfit+(i-nfit)//cal_cluster if i<nfit+ncal else i)
            if shared and ctx=='sourceB'and i==nfit:group=0
            # Same actual witness group IDs across both views and target:
            # one actor/session component, never three independent witnesses.
            for j in range(2):body.write(witness(ctx,left,k,x[i],f'witness:{group}:{j}',labels=labels,source=f'{left}:{j}'))
            p.append(packet(ctx,left))
        specs.append(RegionSpec(ctx,'scope',ctx,1,labels,tuple(p)))
    setup=extract(body,tuple(specs[:2]));byid={p.identity:p.anchor for p in setup.region('sourceA').points}
    assert byid=={p.identity:p.anchor for p in setup.region('sourceB').points}
    inv=tuple(MultiAnchor(byid[k],specs[0].packets[i],specs[1].packets[i],specs[2].packets[i],i//3 if i<nfit else i)for i,k in enumerate(entities[:nfit+ncal]))
    q=tuple(MultiQuery(byid[k],specs[0].packets[i],specs[1].packets[i])for i,k in enumerate(entities)if i>=nfit+ncal)
    return body,tuple(specs),inv[:nfit],inv[nfit:],q,setup,a,b,y

class MultiChartTests(unittest.TestCase):
    def test_complementary_signal_joint_beats_equal_budget_fusion_and_single(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(60,4));b=rng.normal(size=(60,4));y=a+b;g=np.repeat(np.arange(6),10)
        models,_=fit_multichart(a,b,y,g,2);j=models['joint'];f=models['fusion_fit'];eq=models['fusion_equal'];s=models['single_fit_best']
        self.assertEqual(j.map_bytes,f.map_bytes);self.assertEqual(j.map_bytes,eq.map_bytes);self.assertLess(s.map_bytes,j.map_bytes)
        self.assertLess(j.fit_loss,f.fit_loss);self.assertLess(j.fit_loss,s.fit_loss);self.assertEqual(j.unknown_target_rank,2)
        with self.assertRaises(ValueError):j.overlap(a)
        with self.assertRaises(ValueError):j.overlap(a[:,:2],np.column_stack((b,a[:,:2])))
        with self.assertRaises(ValueError):j.matrix[0,0]=0.
        self.assertFalse(j.execution_permitted)

    def test_actual_hkb_exact_current_two_source_regions_and_forgery(self):
        b,s,f,c,q,setup,a,z,y=fixture();before=b.dumps()
        p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15)
        self.assertEqual(p.source_reads,2*len(a));self.assertEqual(p.target_reads,20+len(c));self.assertEqual(b.dumps(),before)
        j=next(v for v in p.models if v.name=='joint');self.assertIsNotNone(j.proof)
        proof=j.proof;self.assertEqual(len(set(proof.fit_components)),10);self.assertEqual(len(set(proof.cal_components)),6)
        self.assertFalse(set(v.anchor for v in q)&set(v.anchor for v in proof.target_support.points))
        out=project_multichart_batch_current(b,proof,q);self.assertEqual(out.status,'candidate_only');self.assertEqual(len(out.points),len(q))
        expected=proof.model.target_overlap(y[-len(q):]);actual=np.asarray([v.overlap for v in out.points]);np.testing.assert_allclose(actual,expected,atol=.25,rtol=0)
        self.assertTrue(all(v.unknown_target_rank==2 and not v.execution_permitted for v in out.points))
        self.assertTrue(all(any(role[1]=='sourceA'for role in v.roles)and any(role[1]=='sourceB'for role in v.roles)for v in out.points))
        fake=replace(proof,model=replace(proof.model,matrix=proof.model.matrix+1.))
        self.assertEqual(project_multichart_batch_current(b,fake,q).status,'forged_or_changed_model')
        # Revoke one actual selected source B observation; whole proof stale.
        i=p.plan.selected[0];b.write(witness('sourceB',f'sourceB:{i}',f'ent{i}',z[i],f'witness:{i//3}:0',labels=s[1].labels,source=f'sourceB:{i}:0',revision=1,present=False),expected_prior=0)
        self.assertEqual(project_multichart_batch_current(b,proof,q).status,'stale_support')

    def test_actual_wrong_source_or_target_association_no_retry(self):
        b,s,f,c,q,setup,a,z,y=fixture();p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,min_coverage=.15)
        i,j=p.plan.selected[:2];ff=list(f);ff[i]=replace(f[i],target=f[j].target);ff[j]=replace(f[j],target=f[i].target)
        bad=acquire_multichart_hkb(b,s[:2],s[2],tuple(ff),c,q,20,min_coverage=.15)
        self.assertEqual(bad.status,'target_identity_not_observed');self.assertEqual(bad.target_reads,20+len(c));self.assertEqual(bad.plan.selected,p.plan.selected)
        qq=(replace(q[0],source_b=q[1].source_b),replace(q[1],source_b=q[0].source_b),*q[2:])
        bad=acquire_multichart_hkb(b,s[:2],s[2],f,c,qq,20,min_coverage=.15)
        self.assertEqual(bad.status,'source_identity_or_query_not_observed');self.assertEqual(bad.target_reads,0)

    def test_actual_cross_view_shared_fit_cal_group_refused_before_target(self):
        b,s,f,c,q,setup,a,z,y=fixture(shared=True);p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20)
        self.assertEqual(p.status,'source_fit_cal_dependency');self.assertEqual(p.target_reads,0)

    def test_expanded_target_support_and_foreign_owner_refuse_before_read(self):
        b,s,f,c,q,setup,a,z,y=fixture();p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15)
        proof=next(v.proof for v in p.models if v.name=='joint');self.assertIsNotNone(proof)
        # Caller-crafted support includes an unrequested held target packet.
        extra=extract(b,(replace(proof.target_support.spec,packets=(*proof.target_support.spec.packets,s[2].packets[len(f)+len(c)])),)).region('target')
        bad=project_multichart_batch_current(b,replace(proof,target_support=extra),q)
        self.assertEqual(bad.status,'invalid_exact_support_scope');self.assertEqual(bad.hkb_calls,0)
        other,*_=fixture(seed=43);bad=project_multichart_batch_current(other,proof,q)
        self.assertEqual(bad.status,'foreign_or_invalid_proof');self.assertEqual(bad.hkb_calls,0)

    def test_unrelated_target_revision_not_dependency_but_selected_target_stale(self):
        b,s,f,c,q,setup,a,z,y=fixture();p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15)
        proof=next(v.proof for v in p.models if v.name=='joint');old=project_multichart_batch_current(b,proof,q);j=len(f)+len(c)
        b.write(witness('target',f'target:{j}',f'ent{j}',y[j],f'witness:{j}:0',labels=s[2].labels,source=f'target:{j}:0',revision=1,present=False),expected_prior=0)
        new=project_multichart_batch_current(b,proof,q);self.assertEqual(new.status,'candidate_only');self.assertEqual(old.points,new.points)
        i=p.plan.selected[0];b.write(witness('target',f'target:{i}',f'ent{i}',y[i],f'witness:{i//3}:0',labels=s[2].labels,source=f'target:{i}:0',revision=1,present=False),expected_prior=0)
        self.assertEqual(project_multichart_batch_current(b,proof,q).status,'stale_support')

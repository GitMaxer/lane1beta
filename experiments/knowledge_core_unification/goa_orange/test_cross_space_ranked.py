"""Actual HKB partial ranked overlap; source-local dependency qualification."""
from dataclasses import replace
import unittest
import numpy as np

from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,extract
from .cross_space_ranked import align_ranked,project_ranked_current,prepare_ranked,project_ranked_prepared_current
from .reduced_rank_interspace import RankMap
from .test_cross_space import packet,witness


def rectangular_world(seed=13,*,ds=6,dt=4,rank=2,nfit=18,ncal=6,nhold=12,
                      fit_cluster=1,cal_cluster=1,leak=False,cal_shift=False,
                      rank_zero=False,noise=.025,scale=1.5,low_intrinsic=False):
    rng=np.random.default_rng(seed)
    n=nfit+ncal+nhold
    x=rng.uniform(-.085,.085,(n,ds))
    if rank_zero:
        x[:]=0.
    U=np.linalg.qr(rng.normal(size=(ds,rank)))[0]
    if low_intrinsic:
        # Large explicit charts whose true common support is rank-limited.
        # This is controlled geometry for transport size, not actual language.
        latent=rng.uniform(-.18,.18,(n,rank))
        x=latent@U.T+rng.normal(0.,.002,(n,ds))
        if rank_zero:x[:]=0.
    V=np.linalg.qr(rng.normal(size=(dt,dt)))[0]
    Q=V[:,:rank].T
    t=rng.uniform(-.02,.02,dt)
    z=(x@U)*scale
    noise_values=rng.normal(0.,noise,(n,dt-rank))
    noise_values=np.clip(noise_values,-.06,.06)
    y=z@Q+t+noise_values@V[:,rank:].T
    if cal_shift:y[nfit:nfit+ncal]+=.15*Q[0]
    source_labels=tuple(LABELS[:ds//2])
    target_labels=tuple(LABELS[ds//2:ds//2+dt//2]) if (ds+dt)//2<=len(LABELS) else tuple(LABELS[:dt//2])
    entities=tuple(f"entity{i:04d}"for i in range(n))
    ids=(*entities,*(f"{ctx}:{i}"for ctx in ("source","target")for i in range(n)))
    body=KnowledgeBody(f"ranked-world-{seed}",ids,{"loc":("observer","object")})
    data={};specs=[]
    for ctx,labels,coords in (("source",source_labels,x),("target",target_labels,y)):
        p=[]
        for i,k in enumerate(entities):
            left=f"{ctx}:{i}"
            for g in range(2):
                block=f"fit:{i//fit_cluster}"if i<nfit else (
                      f"cal:{(i-nfit)//cal_cluster}"if i<nfit+ncal else f"held:{i}")
                group=f"{ctx}:{block}:{g}"
                if leak and i==nfit:group=f"{ctx}:fit:0:{g}"
                source=f"{left}:{g}"
                row=witness(ctx,left,k,coords[i],group,labels=labels,source=source)
                body.write(row);data[ctx,i,g]=(source,group)
            p.append(packet(ctx,left))
        specs.append(RegionSpec(ctx,"scope",ctx,1,labels,tuple(p)))
    # Target-held points are never read in the atlas used to fit/CAL.
    atlas=extract(body,(specs[0],replace(specs[1],packets=specs[1].packets[:nfit+ncal])))
    anchors={p.identity:p.anchor for p in atlas.region("source").points}
    f=tuple(anchors[k]for k in entities[:nfit])
    c=tuple(anchors[k]for k in entities[nfit:nfit+ncal])
    h=tuple(anchors[k]for k in entities[nfit+ncal:])
    return body,tuple(specs),atlas,f,c,h,x,y,data


class RankedAtlasTests(unittest.TestCase):
    def test_partial_different_width_source_current_and_no_target_fill(self):
        for ds,dt in ((6,4),(4,6),(8,12)):
            b,s,a,f,c,h,x,y,data=rectangular_world(ds=ds,dt=dt,nfit=24,ncal=6)
            before=b.dumps()
            m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                            ranks=(1,2),tolerance=.045,min_cal_coverage=.3)
            self.assertEqual(m.status,"partial_overlap_candidate")
            model=m.candidate
            self.assertEqual(model.map.effective_rank,2)
            self.assertEqual(model.map.unknown_target_rank,dt-2)
            self.assertEqual(model.map.map_bytes,(ds*2+2*dt+dt)*8)
            self.assertFalse(set(h)&{p.anchor for p in a.region("target").points})
            out=project_ranked_current(b,a,model,h)
            self.assertEqual(out.status,"candidate_only")
            self.assertEqual(out.hkb_calls,2*(len(f)+len(c))+len(h))
            truth=extract(b,(replace(s[1],packets=s[1].packets[len(f)+len(c):]),))
            for k,p in zip(h,out.points,strict=True):
                real=np.asarray(truth.region("target").point(k).coordinate)
                actual_z=(real-model.map.origin)@model.map.Q.T
                np.testing.assert_allclose(p.overlap_coordinates,actual_z,atol=.055,rtol=0)
                self.assertEqual(len(p.overlap_coordinates),2)
                self.assertEqual(p.unknown_target_rank,dt-2)
                self.assertFalse(hasattr(p,"approximate_full"))
                self.assertFalse(hasattr(p,"coordinate"))
                self.assertFalse(p.execution_permitted)
                self.assertEqual(p.map_digest,model.digest)
                self.assertEqual(len(p.pins),4*(len(f)+len(c))+2)
                self.assertTrue(all(pin not in p.pins for pin in truth.region("target").point(k).pins))
            self.assertEqual(b.dumps(),before)

    def test_revocation_and_revision_locality(self):
        b,s,a,f,c,h,x,y,data=rectangular_world()
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                        tolerance=.05).candidate
        base=project_ranked_current(b,a,m,(h[1],))
        self.assertEqual(base.status,"candidate_only")
        # A revision to non-support, non-requested source query does not
        # stale the map or the protected projected point.
        i=len(f)+len(c)
        k=h[0]
        changed=x[i].copy();changed[0]+=.025
        for g in range(2):
            source,group=data["source",i,g]
            b.write(witness("source",f"source:{i}",f"entity{i:04d}",changed,group,
                    labels=s[0].labels,source=source,revision=1),expected_prior=0)
        still=project_ranked_current(b,a,m,(h[1],))
        self.assertEqual(still.points[0],base.points[0])
        mixed=project_ranked_current(b,a,m,(k,h[1]))
        self.assertEqual(mixed.status,"partially_admitted")
        self.assertEqual(mixed.points[0].status,"stale_projected_point")
        self.assertEqual(mixed.points[1],base.points[0])
        # Freshly extracted changed source point can use same map; exact
        # current source receipt is new, support digest unchanged.
        new=extract(b,(s[0],replace(s[1],packets=s[1].packets[:len(f)+len(c)])))
        p=project_ranked_current(b,new,m,(k,)).points[0]
        self.assertEqual(p.status,"partial_overlap_candidate")
        self.assertEqual(p.support_digest,m.support_digest)
        self.assertTrue(all(pin[1]==1 for pin in p.pins if pin[0].startswith(f"source:{i}:")))
        # Target-held query is irrelevant to source-only projection.
        ev=extract(b,(replace(s[1],packets=(s[1].packets[i],)),))
        b.revoke(ev.regions[0].points[0].pins[0])
        self.assertEqual(project_ranked_current(b,a,m,(h[1],)).status,"candidate_only")
        # A map support witness is different: revoke => all projected claims stale.
        b.revoke(a.region("target").point(f[0]).pins[0])
        stale=project_ranked_current(b,a,m,(h[1],h[2]))
        self.assertEqual(stale.status,"stale_support_hkb")
        self.assertFalse(stale.points)

    def test_rank_and_group_obstruction(self):
        b,s,a,f,c,h,*_=rectangular_world(fit_cluster=2)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                        tolerance=.05)
        self.assertEqual(m.fit_components,len(f)//2)
        self.assertEqual(m.validation_components,len(c))
        self.assertIsNotNone(m.candidate)
        b,s,a,f,c,h,*_=rectangular_world(fit_cluster=99)
        self.assertEqual(align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c).status,
                         "insufficient_independent_groups")
        b,s,a,f,c,h,*_=rectangular_world(leak=True)
        self.assertEqual(align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c).status,
                         "nonindependent_validation_groups")
        b,s,a,f,c,h,*_=rectangular_world(cal_cluster=99)
        self.assertEqual(align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c).status,
                         "insufficient_independent_groups")
        b,s,a,f,c,h,*_=rectangular_world(rank_zero=True)
        self.assertEqual(align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c).status,
                         "rank_zero_no_overlap")

    def test_independent_cal_support_and_gain_guards(self):
        b,s,a,f,c,h,*_=rectangular_world(cal_shift=True)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       tolerance=.04)
        self.assertEqual(m.status,"inconsistent_overlap_validation")
        b,s,a,f,c,h,*_=rectangular_world()
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                         min_cal_coverage=.99999)
        self.assertEqual(m.status,"insufficient_partial_coverage")
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       tolerance=.05,min_gain=.9999999)
        self.assertEqual(m.status,"no_overlap_gain_over_mean")

    def test_prepared_numerical_reuse_still_reads_every_current_source(self):
        import pickle
        b,s,a,f,c,h,*_=rectangular_world()
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       tolerance=.05).candidate
        p=prepare_ranked(b,a,m)
        self.assertEqual(p.status,"prepared_numerical_only")
        self.assertEqual(p.hkb_calls,2*(len(f)+len(c)))
        with self.assertRaises(TypeError):pickle.dumps(p.prepared)
        with self.assertRaises(AttributeError):p.prepared._digest="forged"
        old=project_ranked_current(b,a,m,h[:4])
        new=project_ranked_prepared_current(b,a,p.prepared,h[:4])
        self.assertEqual(old,new)
        clone=KnowledgeBody.loads(b.dumps())
        self.assertEqual(project_ranked_prepared_current(clone,a,p.prepared,h[:4]).status,
                         "foreign_prepared_owner")
        # Every requested source frame is still checked, even if numerical
        # map and all other current source queries remain identical.
        b.revoke(a.region("source").point(h[0]).pins[0])
        strict=project_ranked_current(b,a,m,h[:4])
        cached=project_ranked_prepared_current(b,a,p.prepared,h[:4])
        self.assertEqual(strict,cached)
        self.assertEqual(cached.points[0].status,"stale_projected_point")
        b.revoke(a.region("target").point(f[0]).pins[0])
        strict=project_ranked_current(b,a,m,h[:4])
        cached=project_ranked_prepared_current(b,a,p.prepared,h[:4])
        self.assertEqual(strict,cached)
        self.assertEqual(cached.status,"stale_support_hkb")
        self.assertEqual(cached.hkb_calls,2*(len(f)+len(c))+4)
        self.assertEqual(prepare_ranked(b,a,m).status,"stale_support_hkb")

    def test_forged_rank_map_refuses(self):
        b,s,a,f,c,h,*_=rectangular_world()
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       tolerance=.05).candidate
        numeric=RankMap(m.map.P,m.map.Q,m.map.origin+.2,m.map.kind,m.map.requested_rank,m.map.fraction)
        fake=replace(m,map=numeric)
        p=project_ranked_current(b,a,fake,h)
        self.assertEqual(p.status,"unqualified_transform")
        self.assertFalse(p.points)


if __name__=="__main__":
    unittest.main()

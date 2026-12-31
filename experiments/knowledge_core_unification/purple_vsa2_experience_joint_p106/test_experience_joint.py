"""Matched real Wave15A APIs on synthetic source-witnessed worlds."""
import unittest
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch
import numpy as np

from ..global_merge.experience_core import Experience,ExperienceCore
from ..hkb.bound_world import HOME,PATHS,calibration,world,paired,report,target,read_packet
from ..hkb.body import _receipt
from ..hkb.contract import decode,encode,Query
from ..hkb.lattice import Field
from ..hkb.superposition import Memory,Page,values,address,_directory
from ..hkb.trajectory import freeze
from ..hmce.vsa2_projector.morph_benchmark import Stream
from ..purple_vsa2_joint_trajectory_p101 import joint_trajectory
from ..purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES,assert_components
from .experience_joint import read,current


def setup(seed,n=4):
    w=world(seed,n,reserved=("chart-source","new-subject"))
    for g in ("red","blue"):
        w.body.write(report("obs-held-0",g,"held-0",{k:MIX for k in AXES},1),expected_prior=0)
    core=ExperienceCore(w.body,"purple-shared",scope=HOME[0])
    s=Stream(seed);s.context=HOME[1]
    cal,maps,_=calibration(seed)
    theta=freeze(cal,HOME,("a","b"))
    def qualify(rows):
        return tuple(Experience(paired("chart-"+x.group,x.group,"fit","chart-source","sense","sensor",{},{}),
                                s.sensor,x.point) for x in rows)
    cohort=(qualify(s.samples(0,72)),qualify(s.samples(0,32)),qualify(s.samples(4,48)))
    return w,core,s,s.samples(0,1)[0].point,theta,maps,cohort


def acquire(c,s,cohort):
    out=c.acquire(HOME[1],s.sensor,*cohort,expected_digest=c.digest())
    assert out["geometry_changed"]


class ExperienceJointTests(unittest.TestCase):
    def test_matched_lifecycle_and_frozen_operators(self):
        for seed in (9811,9821,9833):
            for width in (256,512):
                w,c,s,v,p,maps,cohort=setup(seed)
                kw=dict(width=width,seed=seed)
                query=w.queries["held-0"];raw=alt(query,[(P,P),(Q,Q)])
                path=PATHS[0]
                before=read(c,raw,v,p,path,**kw)
                self.assertEqual(before.frame.status,"unknown")
                self.assertEqual(decode(before.frame.navigation)["read"]["facts"]["evidence"]["status"],"observed")
                acquire(c,s,cohort)
                f=read(c,raw,v,p,path,**kw)
                self.assertEqual(f.frame.status,"inferred_alternatives")
                self.assertTrue(current(c,raw,v,p,path,f,**kw))
                self.assertFalse(f.execution_permitted)
                ref=read(c,raw,v,p,path,batched=False,**kw)
                for a,b,pair in zip(f.frame.branches,ref.frame.branches,[(P,P),(Q,Q)],strict=True):
                    self.assertEqual(a.identity,b.identity)
                    assert_components(self,a.components,target(dict(zip(AXES,pair)),path,maps))
                    assert_components(self,b.components,target(dict(zip(AXES,pair)),path,maps))
                cross=read(c,alt(query,[(P,Q),(Q,P)]),v,p,path,**kw)
                self.assertNotEqual(cross.frame.branches,f.frame.branches)
                for branch,pair in zip(cross.frame.branches,[(P,Q),(Q,P)],strict=True):
                    assert_components(self,branch.components,target(dict(zip(AXES,pair)),path,maps))
                for a,b in zip(cross.frame.marginals,f.frame.marginals,strict=True):
                    self.assertEqual(a[0],b[0])
                    np.testing.assert_allclose(a[1],b[1],atol=1e-10)
                frozen=ExperienceCore.restore(c.snapshot())
                frozen_before=read(frozen,raw,v,p,path,**kw)
                protected=w.queries["held-1"];old=c.read(protected,v,p,path,**kw)
                for g in ("red","blue"):
                    c.revise((report("obs-held-0",g,"held-0",{AXES[0]:P,AXES[1]:MIX},2),),
                             expected_digest=c.digest())
                    after=read(c,raw,v,p,path,**kw)
                    self.assertEqual(after.frame.status,"alternative_refused")
                    self.assertFalse(after.frame.marginals)
                    self.assertFalse(any(b.components for b in after.frame.branches))
                    self.assertEqual(after.frame.theta,f.frame.theta)
                    self.assertNotEqual(after.generation,f.generation)
                    self.assertFalse(current(c,raw,v,p,path,f,**kw))
                self.assertEqual(read(frozen,raw,v,p,path,**kw),frozen_before)
                x,y=decode(old.trajectory),decode(c.read(protected,v,p,path,**kw).trajectory)
                self.assertEqual(x["facts"],y["facts"])
                for (k,a),(l,b) in zip(x["inferred"],y["inferred"],strict=True):
                    self.assertEqual(k,l);np.testing.assert_allclose(a,b,atol=1e-10)

    def test_scope_and_revoked_chart(self):
        w,c,s,v,p,maps,cohort=setup(9811);acquire(c,s,cohort)
        raw=alt(w.queries["held-0"],[(P,P),(Q,Q)])
        foreign=("foreign",HOME[1],HOME[2])
        c.revise(tuple(report("foreign",g,"new-subject",{k:MIX for k in AXES},place=foreign)
                       for g in ("red","blue")),expected_digest=c.digest())
        other=read(c,alt(read_packet("new-subject",place=foreign),[(P,P),(Q,Q)]),v,p,PATHS[0])
        self.assertEqual(other.frame.status,"wrong_scope_navigation")
        self.assertFalse(other.frame.branches)
        self.assertEqual(decode(other.frame.navigation)["read"]["facts"]["evidence"]["status"],"observed")
        _,body=c.views()
        pin=body._active[decode(cohort[0][0].packet)["source"]][0]
        c.revise(revocations=(_receipt(pin),),expected_digest=c.digest())
        out=read(c,raw,v,p,PATHS[0])
        self.assertEqual(out.frame.status,"stale_navigation")
        self.assertFalse(out.frame.branches)
        self.assertEqual(decode(out.frame.navigation)["read"]["facts"]["evidence"]["status"],"observed")

    def test_local_rehashed_coherent_M_refused_in_batch_and_reference(self):
        w,c,s,v,p,maps,cohort=setup(9833);acquire(c,s,cohort)
        q=w.queries["held-0"];data=decode(alt(q,[(P,P),(Q,Q)]))
        for i in AXES:data["cue64"][i]=.5
        raw=encode(data)
        kw=dict(width=256,seed=9833)
        self.assertEqual(read(c,raw,v,p,PATHS[0],**kw).frame.status,"inferred_alternatives")
        key=(("sense",),256,9833);m=c._memory[key];addr=address(Query.parse(q))
        page=next(x for x in m.pages if any(slot.key==addr for slot in x.slots))
        slot=next(s for s in page.slots if s.key==addr)
        f=page.unbind(m.seed)[addr]
        changed=Field(tuple((i,level,(.25,.5,.25)) for i,level,pr in f.rows))
        corrupt=Page(page.slots,(page.vector+slot.columns(m.width,m.seed)@(values(changed)-values(f))).astype("<f8").tobytes())
        pages=tuple(corrupt if x is page else x for x in m.pages)
        digest=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
        for x in pages:digest.update(x.signal)
        fabricated=replace(m,pages=pages,generation=digest.hexdigest())
        self.assertTrue(fabricated.content_current())
        self.assertEqual(fabricated.recover(addr)[0],"recovered")
        c._memory[key]=fabricated
        for batch in (False,True):
            out=read(c,raw,v,p,PATHS[0],batched=batch,**kw)
            self.assertEqual(out.frame.status,"alternative_refused")
            self.assertTrue(all(b.status=="interference" and not b.components for b in out.frame.branches))

    def test_owner_generation_change_during_read(self):
        w,c,s,v,p,maps,cohort=setup(9821);acquire(c,s,cohort)
        raw=alt(w.queries["held-0"],[(P,P),(Q,Q)])
        original=joint_trajectory._batch
        def intervened(*args):
            result=original(*args)
            c.revise((report("obs-held-0","red","held-0",{AXES[0]:P,AXES[1]:MIX},2),),expected_digest=c.digest())
            return result
        with patch.object(joint_trajectory,"_batch",side_effect=intervened):
            with self.assertRaisesRegex(ValueError,"experience generation changed"):
                read(c,raw,v,p,PATHS[0])

    def test_wave15b_shared_copy_on_write_page_reuse(self):
        w,c,s,v,p,maps,cohort=setup(9847,24)
        acquire(c,s,cohort)
        q=w.queries["held-0"];raw=alt(q,[(P,P),(Q,Q)])
        kw=dict(width=256,seed=9847)
        before=read(c,raw,v,p,PATHS[0],**kw)
        self.assertEqual(before.frame.status,"inferred_alternatives")
        key=(("sense",),256,9847);old=c._memory[key]
        addr=address(Query.parse(q))
        protected=next(x for x in old.pages if any(slot.key==addr for slot in x.slots))
        other=next(x for x in old.pages if x is not protected).slots[0].key[-2]
        c.revise((report("obs-"+other,"red",other,w.states[other],1),),expected_digest=c.digest())
        self.assertIn(key,c._trackers)
        after=read(c,raw,v,p,PATHS[0],**kw)
        self.assertNotIn(key,c._trackers)
        fresh=c._memory[key]
        self.assertTrue(old.current())
        self.assertTrue(fresh.current())
        self.assertIsNot(old.owner,fresh.owner)
        self.assertTrue(any(x is protected for x in fresh.pages))
        self.assertEqual(before.frame.branches,after.frame.branches)
        self.assertEqual(before.frame.theta,after.frame.theta)
        self.assertNotEqual(before.generation,after.generation)

if __name__=="__main__":unittest.main()

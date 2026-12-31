import unittest
import numpy as np
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import HOME,PATHS,ROLES,calibration as laws,paired,target,read_packet,report
from ..hkb.trajectory import freeze
from ..hkb.contract import LABELS,decode,encode
from ..hkb.lattice import Field
from ..hmce.vsa2_projector.morph_benchmark import Stream
from .manifold_world import calibration,draw,write
from .manifold import fit
from .experience import CompressedExperience

def state_packet(who,state,group,revision):
    packet=decode(report("obs-"+who,group,who,{i:p for i,(l,p) in state.items()},revision))
    packet["after_levels"]={LABELS[i]:l for i,(l,p) in state.items()}
    return encode(packet)

def setup(seed):
    rng=np.random.default_rng(seed)
    states={f"held-{i}":draw(rng) for i in range(32)}
    b=KnowledgeBody("compressed-experience",[*states,"sensor","chart-source","new-subject"],{"sense":ROLES},deep_limit=4096)
    for who,state in states.items():write(b,who,state)
    chart=fit(calibration(seed),HOME,"sense")
    core=ExperienceCore(b,"compressed-shared-experience",scope=HOME[0])
    adapter=CompressedExperience(core,(chart,),seed=seed)
    st=Stream(seed);st.context=HOME[1]
    def qualify(rows):
        return tuple(Experience(paired("chart-"+w.group,w.group,"fit","chart-source","sense","sensor",{},{}),st.sensor,w.point) for w in rows)
    cohort=(qualify(st.samples(0,72)),qualify(st.samples(0,32)),qualify(st.samples(4,48)))
    cb,maps,_=laws(seed);theta=freeze(cb,HOME,("a","b"))
    return core,adapter,st,cohort,states,theta,maps,chart

class ExperienceTests(unittest.TestCase):
    def test_current_shared_generation_and_compressed_handoff(self):
        for seed in (9973,9983):
            core,a,st,cohort,states,theta,maps,chart=setup(seed)
            view=st.samples(0,1)[0].point;q=read_packet("held-0");p=PATHS[0]
            before=a.read(q,view,theta,p);self.assertEqual(before.status,"unknown")
            result=core.acquire(HOME[1],st.sensor,*cohort,expected_digest=core.digest())
            self.assertTrue(result["geometry_changed"])
            prior=a.read(q,view,theta,p);r=core.read(q,view,theta,p)
            self.assertEqual(prior.status,r.status);self.assertEqual(prior.navigation,r.navigation);self.assertEqual(prior.status,"inferred")
            self.assertEqual(a.allocation()["compressed"],32)
            expected=target({i:p for i,(l,p) in states["held-0"].items()},p,maps)
            for i,v in expected.items():np.testing.assert_allclose(dict(decode(prior.trajectory)["inferred"])[LABELS[i]],v,atol=1e-10)
            cue=Field(tuple(sorted((i,l,p) for i,(l,p) in states["held-0"].items())))
            s0=a.search(HOME,"sense","agent","patient",cue,view,min_margin=1e-6)
            self.assertEqual(s0.status,"candidate_only");self.assertEqual(s0.search.candidate[5],"held-0")
            frozen=CompressedExperience(ExperienceCore.restore(core.snapshot()),(chart,),seed=seed)
            # Same cue and independent evidence, update M without changing A or Θ.
            for j,g in enumerate((f"fit-held-0-u",f"fit-held-0-v")):
                new=states["held-2"]
                core.revise((state_packet("held-0",new,g,1),),expected_digest=core.digest())
                rr=a.read(q,view,theta,p);self.assertEqual(rr.status,("disputed_field","inferred")[j])
            self.assertNotEqual(rr.memory,prior.memory);self.assertEqual(rr.theta,prior.theta);self.assertEqual(rr.atlas,prior.atlas)
            self.assertEqual(frozen.read(q,view,theta,p),prior)
            # Existing native-view authority is not silently trusted after revoke.
            _,body=core.views();pin=body._active[decode(cohort[0][0].packet)["source"]][0]
            core.revise(revocations=(_receipt(pin),),expected_digest=core.digest())
            refused=a.search(HOME,"sense","agent","patient",cue,view)
            self.assertEqual(refused.status,"stale_navigation");self.assertIsNone(refused.search)
            refused_read=a.read(q,view,theta,p)
            self.assertEqual(refused_read.status,"stale_navigation");self.assertIsNone(refused_read.trajectory)
            self.assertEqual(decode(refused_read.navigation)["read"]["facts"]["evidence"]["status"],"observed")
            self.assertFalse(decode(refused_read.wire())["execution_permitted"])
    def test_cost_policy_same_current_core(self):
        core,a,st,cohort,states,theta,maps,chart=setup(9989)
        view=st.samples(0,1)[0].point;q=read_packet("held-0");p=PATHS[0]
        core.acquire(HOME[1],st.sensor,*cohort,expected_digest=core.digest())
        policy=CompressedExperience(core,(chart,),seed=9989,mode="adaptive")
        r=policy.read(q,view,theta,p);plain=a.read(q,view,theta,p)
        self.assertEqual(r.status,"inferred");self.assertEqual(r.navigation,plain.navigation)
        self.assertEqual(policy.allocation()["decision"]["reason"],"full_cost_preferred")
        np.testing.assert_allclose([v for _,v in decode(r.trajectory)["inferred"]],
                                   [v for _,v in decode(plain.trajectory)["inferred"]],atol=1e-10)
        cue=Field(tuple(sorted((i,l,p) for i,(l,p) in states["held-0"].items())))
        s=policy.search(HOME,"sense","agent","patient",cue,view,min_margin=1e-6)
        self.assertEqual(s.status,"candidate_only");self.assertEqual(s.search.candidate[5],"held-0")
if __name__=="__main__":unittest.main()

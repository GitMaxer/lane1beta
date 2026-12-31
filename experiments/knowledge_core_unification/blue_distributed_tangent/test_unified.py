import unittest
import numpy as np
from experiments.hmce.typed_atlas.typed_atlas import ParameterSpec
from ..hkb.bound_world import world,calibration,record,report,read_packet,HOME,PATHS,target,ROLES
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode,LABELS
from ..hkb.superposition import Memory
from ..hkb.trajectory import freeze
from ..hmce.vsa2_projector.atlas_benchmark import World
from ..hmce.vsa2_projector.semantic_atlas import Catalog
from ..global_merge.unified_read import read as reference
from .memory import TangentMemory
from .unified import read,current,interval

def setup(seed):
    a=Catalog("tangent-unified");s=World(seed);s.ctx=HOME[1]
    a.birth(s.ctx,s.obs(s.x(0,128)),s.obs(s.x(0,48)),s.obs(s.x(4,48)))
    cb,maps,_=calibration(seed)
    return a,s.x(0,1)[0],freeze(cb,HOME,("a","b")),maps

class UnifiedTests(unittest.TestCase):
    def test_masked_distributed_handoff(self):
        for seed in (9613,9619):
            a,v,theta,maps=setup(seed)
            w=world(seed,16);q=w.queries["held-0"];p=PATHS[0];b=w.body
            m=TangentMemory.acquire(b,("sense",),seed=seed);stock=Memory.acquire(b,("sense",),seed=seed)
            r=read(m,theta,q,a,v,p);s=reference(stock,theta,q,a,v,p)
            self.assertEqual(r.status,s.status)
            self.assertEqual(r.navigation,s.navigation)
            self.assertEqual(r.status,"inferred");self.assertTrue(current(m,theta,q,a,v,p,r))
            old=decode(r.trajectory);state={i:tuple(np.roll(x,1)) for i,x in w.states["held-0"].items()}
            b.write(report("obs-held-0","red","held-0",state,1),expected_prior=0)
            self.assertEqual(read(m,theta,q,a,v,p).status,"stale")
            m=m.refresh();self.assertEqual(read(m,theta,q,a,v,p).status,"disputed_field")
            b.write(report("obs-held-0","blue","held-0",state,1),expected_prior=0)
            m=m.refresh();changed=read(m,theta,q,a,v,p)
            self.assertEqual(changed.status,"inferred")
            self.assertEqual(changed.atlas,r.atlas);self.assertEqual(changed.theta,r.theta)
            self.assertNotEqual(decode(changed.trajectory)["inferred"],old["inferred"])
            pred=dict(decode(changed.trajectory)["inferred"])
            for i,x in target(state,p,maps).items():np.testing.assert_allclose(pred[LABELS[i]],x,atol=1e-10)
            ood=read(m,theta,q,a,np.full(64,1000.),p)
            self.assertEqual(ood.status,"unknown");self.assertIsNone(ood.trajectory)
            self.assertEqual(decode(ood.navigation)["read"]["facts"],decode(changed.navigation)["read"]["facts"])
            self.assertFalse(decode(changed.wire())["execution_permitted"])
    def test_factual_interval_revision_and_conflict(self):
        seed=9623;a,v,theta,_=setup(seed);path=PATHS[0];q=read_packet("held-0")
        state=world(seed,1).states["held-0"]
        b=KnowledgeBody("interval-tangent",["held-0","sensor"],{"sense":ROLES},
                        parameters=(ParameterSpec("duration","float64","ms",0.,1000.),))
        def write(g,rev,value):
            row=decode(report("obs-held-0",g,"held-0",state,rev))
            if value is not None:row["intervals"]={"duration":{"unit":"ms","low":value,"high":value}}
            return b.write(encode(row),expected_prior=rev-1 if rev else None).receipt
        for g in ("red","blue"):write(g,0,0.)
        m=TangentMemory.acquire(b,("sense",),seed=seed);f=read(m,theta,q,a,v,path)
        def consume(m,f):return interval(m,theta,q,a,v,path,f,"duration","ms","float64")
        self.assertEqual(consume(m,f).value,(0.,0.))
        write("red",1,15.);self.assertEqual(consume(m,f).status,"stale")
        m=m.refresh();conflict=read(m,theta,q,a,v,path)
        self.assertEqual(consume(m,conflict).status,"conflict")
        self.assertIsNone(consume(m,conflict).value)
        write("blue",1,15.);m=m.refresh();changed=read(m,theta,q,a,v,path)
        self.assertEqual(consume(m,changed).value,(15.,15.))
        self.assertEqual(decode(f.trajectory)["inferred"],decode(changed.trajectory)["inferred"])
        self.assertEqual(f.atlas,changed.atlas);self.assertEqual(f.theta,changed.theta)
        for g in ("red","blue"):write(g,2,None)
        m=m.refresh();absent=read(m,theta,q,a,v,path)
        self.assertEqual(consume(m,absent).status,"absent");self.assertIsNone(consume(m,absent).value)
        self.assertEqual(interval(m,theta,q,a,v,path,absent,"duration","s","float64").status,"absent")
if __name__=="__main__":unittest.main()

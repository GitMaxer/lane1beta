import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,PATHS,ROLES,calibration,paired,read_packet,report,target
from ..hkb.contract import decode,encode,LABELS
from ..hkb.trajectory import freeze
from ..hmce.vsa2_projector.morph_benchmark import Stream
from .experience_owner import Owner,Experience,_open


def fixture(seed):
    s=Stream(seed)
    ids=[f"sample-{i}" for i in range(160)]
    b=KnowledgeBody("experience",ids+["sensor","held"],{"sense":ROLES})
    owner=Owner(b,HOME,"sensor",seed=seed)
    parts=[];n=0
    state={8:(1.,0.,0.),9:(0.,1.,0.)}
    for phase,rows in enumerate((s.samples(0,72),s.samples(0,32),s.samples(4,48))):
        out=[]
        for j,w in enumerate(rows):
            event=f"sample-{n+j//2}"
            pkt=paired(event,w.group,"fit" if phase==0 else "validate",
                       event,"sense","sensor",{},state)
            out.append(Experience(pkt,"sensor",w.point))
        n+=len(rows)//2
        parts.append(tuple(out))
    return owner,tuple(parts),s,state


class ExperienceOwnerTests(unittest.TestCase):
    def test_joint_acquisition_and_source_revocation(self):
        for seed in (2046,2048):
            with self.subTest(seed=seed):
                o,parts,s,state=fixture(seed)
                start=o.digest()
                r=o.acquire(*parts,expected_digest=start)
                self.assertTrue(r["geometry_changed"])
                self.assertEqual(r["facts_registered"],152)
                self.assertEqual(r["geometry"]["source_pins_added"],152)
                loc,sensor,b,a,pins,width,seed0=_open(o.snapshot())
                self.assertEqual(len(b._active),len(pins))
                # Renaming groups and source IDs on the same event cannot
                # reopen it as an independent geometry calibration example.
                old=o.snapshot()
                dup=decode(parts[0][0].packet)
                dup["source"]="new-source";dup["group"]="new-group"
                with self.assertRaises(ValueError):
                    o.acquire((replace(parts[0][0],packet=encode(dup)),),(),(),
                              expected_digest=o.digest())
                self.assertEqual(o.snapshot(),old)
                # Integrity refusal even after an outer checksum is rebuilt:
                # A registry may not omit its matching B witness manifest.
                import zlib
                from hashlib import sha256
                blob=o.snapshot()
                payload=decode(zlib.decompress(blob[36:]),64<<20)
                payload["pins"].pop()
                raw=encode(payload)
                altered=b"AB02"+sha256(raw).digest()+zlib.compress(raw)
                with self.assertRaises(ValueError):Owner.restore(altered)
                with self.assertRaises(ValueError):Owner.restore(blob[:-1]+bytes([blob[-1]^1]))
                # Both the geometry training receipt and B fact source are the
                # same canonical external observation, not two authorities.
                self.assertTrue(all(b._active[p[0]][0].raw_sha==p[3] for p,_ in pins))
                # Unrelated held witnessed fact is registered in the same owner.
                for g in ("r","b"):
                    o.observe(report("held-obs",g,"held",state),expected_digest=o.digest())
                cal,maps,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0]
                view=s.samples(0,1)[0].point;q=read_packet("held")
                f=o.read(p,q,view,path)
                prepared=o.prepare()
                self.assertEqual(prepared.read(p,q,view,path),f)
                altered=o.prepare()
                altered._body.write(report("foreign","r","held",state))
                with self.assertRaises(ValueError):altered.read(p,q,view,path)
                self.assertEqual(f.status,"inferred")
                self.assertTrue(o.current(p,q,view,path,f))
                t=decode(f.unified)["trajectory"]
                result=dict(t["inferred"])
                for i,v in target(state,path,maps).items():
                    np.testing.assert_allclose(result[LABELS[i]],v,atol=1e-10)
                # Same body correction only moves M, not the A geometry or frozen Θ.
                new={8:(.5,.5,0.),9:(.5,.5,0.)}
                for i,g in enumerate(("r","b")):
                    o.observe(report("held-obs",g,"held",new,1),expected_prior=0,
                              expected_digest=o.digest())
                    after=o.read(p,q,view,path)
                    self.assertEqual(after.status,("disputed_field","inferred")[i])
                self.assertFalse(o.current(p,q,view,path,f))
                with self.assertRaises(ValueError):prepared.read(p,q,view,path)
                self.assertEqual(decode(after.unified)["theta"],decode(f.unified)["theta"])
                self.assertEqual(decode(after.unified)["atlas"],decode(f.unified)["atlas"])
                self.assertNotEqual(decode(after.unified)["trajectory"]["inferred"],t["inferred"])
                # Correlated alternatives can traverse the same owner without
                # introducing a second fact authority or flattening the roles.
                from ..hkb.alternatives import VERSION
                alt=decode(q);alt["version"]=VERSION
                alt.pop("micro");alt.pop("levels")
                alt["cue64"][8]=alt["cue64"][9]=1.
                alt["alternatives"]=[dict(id=f"parse-{i}",mass=.5,dependence="unknown",
                    micro={LABELS[8]:p0,LABELS[9]:p0},
                    levels={LABELS[8]:(8*7+1)%64,LABELS[9]:(9*7+1)%64})
                    for i,p0 in enumerate(([1.,0.,0.],[0.,1.,0.]))]
                corr=o.read(p,encode(alt),view,path)
                self.assertEqual(corr.status,"inferred")
                self.assertEqual(len(decode(corr.unified)["branches"]),2)
                # Revoke an actual A training source. Keep factual authority for
                # unrelated observations; entire geometry is conservatively stale.
                o.revoke(pins[0][0],expected_digest=o.digest())
                stale=o.read(p,q,view,path)
                self.assertEqual(stale.status,"stale_geometry")
                self.assertIsNone(stale.unified)
                self.assertEqual(decode(stale.facts)["facts"]["evidence"]["status"],"observed")
                self.assertEqual(Owner.restore(o.snapshot()).read(p,q,view,path),stale)

    def test_atomic_denials_and_no_geometry_publication(self):
        o,parts,s,state=fixture(2046);before=o.snapshot()
        # Same pair enters calibration and fit; source/subject/group duplication
        # must discard staged B writes as well as A before publication.
        with self.assertRaises(ValueError):
            o.acquire(parts[0],parts[1]+(parts[0][0],),parts[2],
                      expected_digest=o.digest())
        self.assertEqual(o.snapshot(),before)
        invalid=decode(parts[0][0].packet);invalid["origin"]="inferred"
        with self.assertRaises(ValueError):
            o.acquire((replace(parts[0][0],packet=encode(invalid)),)+parts[0][1:],
                      parts[1],parts[2],expected_digest=o.digest())
        self.assertEqual(o.snapshot(),before)
        # Insufficient contrast causes A no-op; qualified external facts remain.
        r=o.acquire(*parts[:2],(),expected_digest=o.digest())
        self.assertFalse(r["geometry_changed"]);self.assertEqual(r["facts_registered"],104)
        self.assertEqual(len(_open(o.snapshot())[2]._active),104)
        prior=o.snapshot()
        with self.assertRaises(ValueError):
            o.acquire(*parts,expected_digest=o.digest())
        self.assertEqual(o.snapshot(),prior)
        with self.assertRaises(ValueError):
            o.observe(report("x","g","held",state),expected_digest="stale")
        self.assertEqual(o.snapshot(),prior)


if __name__=="__main__":
    unittest.main()

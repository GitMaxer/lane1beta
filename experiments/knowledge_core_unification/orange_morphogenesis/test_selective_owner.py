import unittest
import zlib
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import HOME,PATHS,calibration,paired,read_packet,report
from ..hkb.contract import decode,encode,MAX_READ_BYTES
from ..hkb.trajectory import freeze
from .experience_owner import Experience
from .selective_owner import SelectiveOwner,_unseal,_ref
from .test_experience_owner import fixture


def second_parts(s,state,catalog):
    parts=[];n=76
    guards=[w for w in s.samples(0,20) if catalog.route(w.point,HOME[1]).status=="routed"][:4]
    assert guards
    for phase,rows in enumerate((s.samples(1,72),s.samples(1,32),s.samples(4,48),guards)):
        out=[]
        for j,w in enumerate(rows):
            event=f"sample-{n+j//2}"
            pkt=paired(event,w.group,"fit" if phase==0 else "validate",event,
                       "sense","sensor",{},state)
            out.append(Experience(pkt,"sensor",w.point))
        n+=(len(rows)+1)//2
        parts.append(tuple(out))
    return parts


class SelectiveOwnerTests(unittest.TestCase):
    def test_batch_lineage_revocation_keeps_older_chart(self):
        for seed in (2046,2048):
            with self.subTest(seed=seed):
                o,parts,s,state=fixture(seed);owner=SelectiveOwner(o)
                self.assertTrue(owner.acquire(*parts,expected_digest=owner.digest())["geometry_changed"])
                _,bs,_,b,pins,c,_,_=_unseal(owner.snapshot())
                first=bs[0];guard=second_parts(s,state,c)
                res=owner.acquire(*guard[:3],protect=guard[3],expected_digest=owner.digest())
                self.assertTrue(res["geometry_changed"],res)
                _,bs,_,b,pins,c,_,_=_unseal(owner.snapshot())
                self.assertEqual(len(bs),2)
                self.assertEqual(set(bs[1].prior_active),set(first.refs))
                self.assertNotEqual(first.refs,bs[1].refs)
                for g in ("r","b"):
                    owner.observe(report("held-obs",g,"held",state),expected_digest=owner.digest())
                cal,_,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0];q=read_packet("held")
                views=[]
                for k,ref in ((0,first.refs[0]),(1,bs[1].refs[0])):
                    view=next(w.point for w in s.samples(k,48)
                              if (r:=c.route(w.point,HOME[1])).status=="routed"
                              and _ref(r.candidates[0].chart)==ref and r.total_in_support==1)
                    views.append(view)
                prior=[owner.read(p,q,v,path) for v in views]
                self.assertEqual([x.status for x in prior],["inferred","inferred"])
                pin2=next(pin for pin,_ in pins if pin[3] in bs[1].sources)
                owner.revoke(pin2,expected_digest=owner.digest())
                self.assertEqual(owner.invalid_charts(),bs[1].refs)
                first_live=owner.read(p,q,views[0],path)
                self.assertEqual(first_live.status,"inferred")
                self.assertEqual(decode(first_live.unified,MAX_READ_BYTES)["trajectory"]["inferred"],
                                 decode(prior[0].unified,MAX_READ_BYTES)["trajectory"]["inferred"])
                self.assertEqual(decode(first_live.facts,MAX_READ_BYTES)["facts"],
                                 decode(prior[0].facts,MAX_READ_BYTES)["facts"])
                self.assertGreater(len(first_live.facts),65536)
                # The input packet decoder must stay bounded even though
                # internally generated read frames legitimately exceed 64KB.
                with self.assertRaises(ValueError):decode(first_live.facts)
                stale=owner.read(p,q,views[1],path)
                self.assertEqual(stale.status,"stale_geometry");self.assertIsNone(stale.unified)
                self.assertEqual(decode(stale.facts,MAX_READ_BYTES)["facts"],
                                 decode(prior[1].facts,MAX_READ_BYTES)["facts"])
                self.assertEqual(SelectiveOwner.restore(owner.snapshot()).read(p,q,views[0],path),first_live)
                pin1=next(pin for pin,_ in pins if pin[3] in first.sources)
                owner.revoke(pin1,expected_digest=owner.digest())
                self.assertEqual(set(owner.invalid_charts()),set(first.refs+bs[1].refs))
                self.assertEqual(owner.read(p,q,views[0],path).status,"stale_geometry")

    def test_manifest_loss_rejected_even_with_outer_digest(self):
        o,parts,s,state=fixture(2046);owner=SelectiveOwner(o)
        owner.acquire(*parts,expected_digest=owner.digest())
        obj=decode(zlib.decompress(owner.snapshot()[36:]),64<<20)
        obj["batches"][0][1].pop()
        raw=encode(obj)
        corrupt=b"SQ01"+sha256(raw).digest()+zlib.compress(raw)
        with self.assertRaises(ValueError):SelectiveOwner.restore(corrupt)

if __name__=="__main__":
    unittest.main()

"""RFC16 matched causal arbitration, safe capacity and affine consolidation."""
import json
import unittest
from dataclasses import replace
import numpy as np
from semantic_atlas import _json
from semantic_genome import SemanticGenome,restore as restore_genome,capacity_limits,digest,Gene
from genome_homeostasis import (HomeostaticGenome,restore,PairedCredit,alias_proof,chart_signature,
                                VERIFY_WORLDS,ALIAS_TOL,EXTENDED_LIMITS)
from homeostasis_audit import alias_fixture,alias_world
from test_semantic_genome import fixture,world


class HomeostasisTests(unittest.TestCase):
    def test_paired_credit_prior_and_bounded_adaptation(self):
        c=PairedCredit();cell=(1,2)
        self.assertLess(c.value("stable",cell),0)
        self.assertGreater(c.value("volatile",cell),0)
        for _ in range(10):c.observe("stable",cell,.8)
        self.assertGreater(c.value("stable",cell),0)
        for _ in range(30):c.observe("stable",cell,-.9)
        self.assertLess(c.value("stable",cell),0)
        self.assertLessEqual(c.stats["stable",cell][0],1/.15+1e-12)
        self.assertGreater(c.value("volatile",cell),0)

    def test_same_pair_and_prior_choice_no_current_future(self):
        base=fixture();cue=(.4,.4);key=base.charts[-1].id
        from semantic_genome import cue_cell
        cell=cue_cell(cue)
        for _ in range(3):base.context.observe(cell,{key:True})
        m=HomeostaticGenome.from_genome(base,hot_index=False,consolidate=False,extended=False)
        s,b,y=world(base.schema,"pair")
        raw=base.issue(s,b,cue);t=m.issue(s,b,cue)
        self.assertEqual(raw.residents,t.residents);self.assertEqual(raw.pair_products,t.pair_products)
        self.assertEqual(raw.issued,key);self.assertEqual(t.issued,base.active)
        self.assertEqual(m.comparisons,0)
        with self.assertRaises(ValueError):m.observe(t,{})
        with self.assertRaises(ValueError):m.issue(s,b,cue)
        self.assertEqual(m.comparisons,0)
        a=m.observe(t,y);r=base.observe(raw,y)
        self.assertEqual(a["losses"],r["losses"]);self.assertEqual(m.active,base.active)
        self.assertEqual(m.comparisons,1);self.assertGreater(a["net_credit"],0)
        with self.assertRaises(ValueError):m.observe(t,y)

    def test_suspended_comparator_is_null_not_hidden_prediction(self):
        base=fixture();base.suspended=True
        from semantic_genome import cue_cell
        cue=(.4,.4);key=base.charts[-1].id
        for _ in range(3):base.context.observe(cue_cell(cue),{key:True})
        m=HomeostaticGenome.from_genome(base,policy="persistence",hot_index=False,extended=False)
        s,b,y=world(m.schema,"suspended")
        t=m.issue(s,b,cue);self.assertIsNone(t.issued);self.assertEqual(len(t.residents),2)
        r=m.observe(t,y);self.assertEqual(r["continuity_loss"],r["fallback_loss"])

    def test_provisional_recall_does_not_erase_failure_block(self):
        base=fixture()
        m=HomeostaticGenome.from_genome(base,hot_limit=2,consolidate=False)
        # Prior full miss authorized a probe. There are already failed
        # observations; the next short prefix matches a dormant chart.
        m.last_failed=True
        s,b,y=world(m.schema,"old",target=20.)
        # Use actual fresh issue/closure to seed a legitimate block.
        r=m.observe(m.issue(s,b),y)
        self.assertEqual(len(m.buffer),1)
        # Force reliable dormant chart to be excluded from this full pair
        # by choosing two hot false alternatives (no cue conflict).
        good=base.charts[-1].id
        m.hot=(base.charts[0].id,base.charts[1].id);m.home_cursor=1
        m.active=base.charts[0].id;m.suspended=True;m.last_failed=True
        s,b,y=world(m.schema,"prefix",n=32,target=20.)
        for e in b[:12]:y[e.event]=(2.13,)
        t=m.issue(s,b);self.assertNotIn(good,t.residents)
        r=m.observe(t,y);self.assertEqual(r["recall"],good)
        self.assertEqual(len(m.buffer),1);self.assertTrue(m.last_failed)
        # Full success confirms provisional recall and clears the block.
        s,b,y=world(m.schema,"confirm",target=2.13)
        m.observe(m.issue(s,b),y)
        self.assertFalse(m.buffer);self.assertFalse(m.last_failed)

    def test_hot_eviction_does_not_destroy_archive(self):
        base=fixture();m=HomeostaticGenome.from_genome(base,hot_limit=2,consolidate=False)
        old={c.id:c.payload() for c in m.charts}
        cold=[c.id for c in m.charts if c.id not in m.hot]
        evict,promote=m._touch(cold[0])
        self.assertEqual(len(m.hot),2);self.assertEqual(len(evict),1);self.assertEqual(promote,(cold[0],))
        self.assertEqual(old,{c.id:c.payload() for c in m.charts})
        self.assertEqual(capacity_limits(m.archive_limits),EXTENDED_LIMITS)
        self.assertEqual(capacity_limits(base.archive_limits),(16,48))

    def test_extended_capacity_is_explicit_and_pinned(self):
        base=fixture();m=HomeostaticGenome.from_genome(base)
        blob,h=m.checkpoint();r=restore(blob,expected_digest=h,role_snapshot=base.pin)
        self.assertEqual(r.archive_limits,EXTENDED_LIMITS);self.assertEqual(r.checkpoint(),(blob,h))
        p=json.loads(blob);p["payload"]["archive_limits"]=[1000,1000];p["sha256"]=digest(p["payload"])
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot="pin")
        with self.assertRaises(ValueError):capacity_limits((33,96))

    def test_exact_affine_not_tolerance_only(self):
        base,a,b,k,near=alias_fixture()
        rep=base.genes[base.by_id[a].genes[0]];target=base.genes[k]
        proof=alias_proof(rep,target)
        self.assertIsNotNone(proof);self.assertEqual(proof.ratio,2.)
        self.assertLess(proof.bound,ALIAS_TOL)
        self.assertIsNone(alias_proof(rep,base.genes[near]))
        self.assertEqual(chart_signature(base.by_id[a],base.genes),chart_signature(base.by_id[b],base.genes))
        ill=Gene(rep.schema,rep.pin,rep.features,rep.center,np.full(2,1e-20),rep.weights*1e-20)
        self.assertIsNone(alias_proof(rep,ill))

    def test_alias_certification_and_restore(self):
        base,a,b,k,near=alias_fixture();m=HomeostaticGenome.from_genome(base,hot_index=False,extended=False)
        s,bs,y=alias_world(base,"one",1517)
        t=m.issue(s,bs)
        self.assertNotIn(k,m.alias_state)
        with self.assertRaises(ValueError):m.checkpoint()
        m.observe(t,y)
        self.assertLess(len(m.alias_state[k]["worlds"]),VERIFY_WORLDS)
        before=m.checkpoint()
        self.assertEqual(restore(before[0],expected_digest=before[1],role_snapshot=m.pin).checkpoint(),before)
        for i in range(1,12):
            s,bs,y=alias_world(base,f"w{i}",1521+i);m.observe(m.issue(s,bs),y)
        self.assertEqual(len(m.alias_state[k]["worlds"]),VERIFY_WORLDS)
        self.assertIsNotNone(m.proofs.get(k));self.assertNotIn(near,m.proofs)
        blob,h=m.checkpoint();p=json.loads(blob);p["payload"]["alias_state"][0][1]["errors"][0]=.01
        p["sha256"]=digest(p["payload"])
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot=m.pin)

    def test_periodic_alias_audit_fails_closed(self):
        base,a,b,k,near=alias_fixture()
        m=HomeostaticGenome.from_genome(base,hot_index=False,extended=False)
        for i in range(16):
            s,bs,y=alias_world(base,f"audit{i}",1609+i);m.observe(m.issue(s,bs),y)
        self.assertEqual(len(m.alias_state[k]["worlds"]),VERIFY_WORLDS)
        # Inject a deliberately corrupted derived execution transform,
        # not a change to the original immutable gene.
        proof=m.proofs[k];m.proofs[k]=replace(proof,shift=tuple(v+.1 for v in proof.shift))
        m.active=a
        s,bs,y=alias_world(base,"audit-fault",1709)
        t=m.issue(s,bs)
        self.assertIn(b,t.residents)
        r=m.observe(t,y)
        self.assertIn(k,r["alias_revoked"])
        self.assertTrue(m.alias_state[k]["revoked"])
        self.assertLess(r["losses"][b],1e-20)
        blob,h=m.checkpoint()
        self.assertTrue(restore(blob,expected_digest=h,role_snapshot=m.pin).alias_state[k]["revoked"])

    def test_raw_no_override_exact_checkpoint_migration(self):
        base=fixture();blob,h=base.checkpoint()
        restored=restore_genome(blob,expected_digest=h,role_snapshot=base.pin)
        self.assertEqual(restored.checkpoint(),(blob,h))
        m=HomeostaticGenome.from_genome(base,policy="raw",hot_index=False,consolidate=False,extended=False)
        s,b,y=world(m.schema,"fresh")
        t=m.issue(s,b);r=base.issue(s,b)
        self.assertEqual(t.issued,r.issued);self.assertTrue(all(np.array_equal(a,b) for a,b in zip(t.predictions,r.predictions)))
        m.observe(t,y);base.observe(r,y)
        # Base source state is byte-identical after opt-in policy wrapper.
        base_blob,base_h=base.checkpoint()
        p=json.loads(m.checkpoint()[0])["payload"]["base"]
        self.assertEqual(_json(p),base_blob)


if __name__=="__main__":unittest.main()

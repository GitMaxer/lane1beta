"""RFC17: frozen subspaces, paired future receipts, lineage, fail-closed."""
from dataclasses import replace
import json
import unittest
import numpy as np

from semantic_atlas import _json
from semantic_genome import digest,Gene
from functional_modularity import (ModularGenome,restore,module_proof,atom_bank,column_basis,
                                   CHART_TOL,GENE_TOL,VERIFY_WORLDS,AUDIT_PERIOD,
                                   fit_abstraction,materialize,validate_births)
from modularity_audit import fixture,fixture_world,transformed
from genome_audit import Generator
from semantic_genome import SemanticGenome
from genome_homeostasis import HomeostaticGenome
from morphogenesis import Evidence,primitives,pair_codes,_frozen_codes
from emergent_roles import _frozen


def rehash(p):
    p["sha256"]=digest(p["payload"]);return _json(p),p["sha256"]


class ModularTests(unittest.TestCase):
    def setUp(self):
        self.base=fixture(1709)
        self.m=ModularGenome.from_homeostasis(self.base,transfer=False)
        self.keys=tuple(sorted(self.m.genes));self.proof=module_proof(self.m.genes,self.keys)

    def advance(self,n,start=0):
        rec=[]
        for i in range(start,start+n):
            s,b,y=fixture_world(self.m,1709+i,f"test:{i}")
            rec.append(self.m.observe(self.m.issue(s,b),y))
        return rec

    def test_exact_rfc16_migration_and_disabled_control(self):
        before=self.base.checkpoint();m=ModularGenome.from_homeostasis(self.base,execution=False,transfer=False)
        p=json.loads(m.checkpoint()[0]);self.assertEqual(_json(p["payload"]["base"]),before[0])
        self.assertEqual(self.base.checkpoint(),before)
        s,b,y=fixture_world(m,1,"matched")
        t=m.issue(s,b);r=self.base.issue(s,b)
        self.assertEqual(t.residents,r.residents)
        for a,v in zip(t.predictions,r.predictions):np.testing.assert_array_equal(a,v)
        a=m.observe(t,y);q=self.base.observe(r,y)
        self.assertEqual(a["losses"],q["losses"])
        self.assertIsNone(a["module_work"]["module"])

    def test_nonproportional_rank_two_and_full_rank_rejection(self):
        p=self.proof;self.assertIsNotNone(p);self.assertEqual(p.basis.shape,(8,2))
        self.assertEqual(p.raw_macs,48);self.assertEqual(p.factored_macs,28)
        self.assertTrue(all(b<=GENE_TOL for b in p.bounds))
        self.assertFalse(self.base.proofs)
        full=fixture(1729,full_rank=True)
        self.assertIsNone(module_proof(full.genes,tuple(sorted(full.genes))))
        # Near-identical but full rank matters: no forced approximate merge.
        g=self.m.genes[self.keys[-1]]
        altered=Gene(g.schema,g.pin,g.features,g.center,g.scale,g.weights+np.eye(8,3)*.1)
        self.assertIsNone(module_proof({self.keys[0]:self.m.genes[self.keys[0]],altered.id:altered},tuple(sorted((self.keys[0],altered.id)))))

    def test_global_box_envelope_and_frozen_source(self):
        p=self.proof;g=self.m.genes[p.keys[0]]
        rng=np.random.default_rng(42)
        x=rng.choice([-1.,1.],size=(4096,len(p.features)))
        y=(x@p.basis)@p.decoder+p.offset
        for i,k in enumerate(p.keys):
            raw=self.m.genes[k].contribute(x)
            self.assertLessEqual(np.max(np.abs(y[:,i*3:(i+1)*3]-raw)),p.bounds[i])
        self.assertFalse(p.basis.flags.writeable)
        self.assertFalse(g.weights.flags.writeable)

    def test_distinct_closed_worlds_then_live_and_exact_restore(self):
        first=self.advance(2)
        self.assertTrue(all(a["module_work"]["audit"] for a in first))
        state=self.m.module_state[self.proof.id];self.assertEqual(len(state["worlds"]),2)
        blob,h=self.m.checkpoint()
        self.m=restore(blob,expected_digest=h,role_snapshot=self.m.pin)
        self.assertEqual(self.m.checkpoint(),(blob,h))
        self.assertEqual(self.advance(1,2)[0]["module_transition"],"certified")
        a=self.advance(1,3)[0];self.assertTrue(a["module_work"]["modular_issued"])
        self.assertFalse(a["module_work"]["audit"])
        self.assertEqual(a["module_work"]["raw_macs"],0)
        self.assertEqual(len(self.m.module_state[self.proof.id]["checks"]),3)

    def test_rejected_receipt_does_not_consume_evidence(self):
        s,b,y=fixture_world(self.m,18,"retry")
        t=self.m.issue(s,b);self.assertFalse(self.m.module_state)
        with self.assertRaises(ValueError):self.m.observe(t,{})
        with self.assertRaises(ValueError):self.m.issue(s,b)
        with self.assertRaises(ValueError):self.m.checkpoint()
        self.assertFalse(self.m.module_state)
        self.m.observe(t,y)
        self.assertEqual(self.m.module_state[self.proof.id]["audits"],1)
        with self.assertRaises(ValueError):self.m.observe(t,y)

    def test_periodic_per_use_audit_raw_fallback_and_revoke(self):
        self.advance(VERIFY_WORLDS+AUDIT_PERIOD-1)
        state=self.m.module_state[self.proof.id]
        self.assertEqual(state["since_audit"],AUDIT_PERIOD-1)
        p=self.proof
        self.m._module_cache[p.keys]=replace(p,offset=p.offset+.01)
        s,b,y=fixture_world(self.m,123,"bad")
        t=self.m.issue(s,b)
        before=self.base.issue(s,b)
        for a,v in zip(t.predictions,before.predictions):np.testing.assert_array_equal(a,v)
        rec=self.m.observe(t,y)
        self.assertEqual(rec["module_transition"],"revoked");self.assertTrue(state["revoked"])
        self.assertTrue(rec["module_work"]["audit"]);self.assertFalse(rec["module_work"]["modular_issued"])
        self.assertNotEqual(self.m._choose(p.keys).id if self.m._choose(p.keys) else None,p.id)

    def test_numeric_certificate_does_not_override_real_paired_risk(self):
        # Adversarial future aligned with a small but allowed residual.
        # The decision already issued raw; the new receipt must revoke.
        m=ModularGenome.from_homeostasis(fixture(1709,perturbation=8e-6),transfer=False)
        s,b,y=fixture_world(m,194,"risk",n=256)
        t=m.issue(s,b);p,ok,errors,alternative=m._module_pending
        self.assertTrue(ok)
        pairs=[(raw,m.by_id[k].predict(alternative)) for k,raw in zip(t.residents,t.predictions)]
        raw,shadow=max(pairs,key=lambda q:float(np.mean((q[1]-q[0])**2)))
        actual=raw-500*(shadow-raw)
        r=m.observe(t,{e.event:tuple(v) for e,v in zip(b,actual)})
        self.assertTrue(any(not v["passed"] for v in r["module_checks"]))
        self.assertEqual(r["module_transition"],"revoked")
        self.assertTrue(m.module_state[p.id]["revoked"])

    def test_checkpoint_rejects_rehashed_bad_witness(self):
        self.advance(3)
        p=json.loads(self.m.checkpoint()[0]);p["payload"]["state"][0][1]["checks"][0][0]["alternative_loss"]+=1
        blob,h=rehash(p)
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,role_snapshot=self.m.pin)
        p=json.loads(self.m.checkpoint()[0]);p["payload"]["state"][0][1]["worlds"][1]=p["payload"]["state"][0][1]["worlds"][0]
        blob,h=rehash(p)
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,role_snapshot=self.m.pin)

    def test_gain_amplification_suspends_module(self):
        p=self.proof
        c=self.m.charts[0]
        # An extreme gain could magnify a tiny gene approximation.
        amplified=replace(c,gains=np.array([1e12]))
        self.m.charts=(amplified,)+self.m.charts[1:]
        self.assertFalse(self.m._eligible(p))

    def test_atom_basis_is_frozen_source_direction_not_outcome_fit(self):
        bank=atom_bank(self.m.genes)
        self.assertEqual(len(bank),2)
        for atom in bank:
            g=self.m.genes[atom.source];x=g.weights[:,atom.column]/g.scale
            np.testing.assert_array_equal(atom.vector,x/np.max(np.abs(x)))
        self.assertEqual(tuple(a.id for a in bank),tuple(a.id for a in atom_bank(dict(reversed(list(self.m.genes.items()))))))

    @classmethod
    def setUpClass(cls):
        # Actual RFC14-learned source; one deterministic small online
        # transfer trace shared by the tests below.
        g=Generator(1711);b=SemanticGenome.from_morphogenesis(g.warm(),routing=False)
        h=HomeostaticGenome.from_genome(b,hot_limit=5,policy="persistence")
        m=ModularGenome.from_homeostasis(h,execution=False)
        cls.initial=tuple(c.id for c in m.charts)
        for i in range(14):
            s,bs,y=transformed(g,"AX");m.observe(m.issue(s,bs),y)
        cls.migrated=m;cls.after=m.checkpoint()

    def test_actual_online_materialized_transfer_lineage(self):
        m=self.migrated
        self.assertEqual(tuple(c.id for c in m.charts[:3]),self.initial)
        r=next(json.loads(r) for r in m.receipts if "abstraction" in json.loads(r))
        self.assertTrue(r["accepted"]);self.assertEqual(r["kind"],"flat")
        self.assertEqual(r["fit_coefficients"],r["abstraction"]["coefficients"])
        self.assertTrue(all(a["source"] in m.genes for a in r["abstraction"]["atoms"]))
        self.assertEqual(len(set(r["fit_worlds"]+r["select_worlds"]+r["cal_worlds"])),7)
        validate_births(m)
        self.assertEqual(restore(self.after[0],expected_digest=self.after[1],role_snapshot=m.pin).checkpoint(),self.after)

    def test_tampered_transfer_receipt_rejected(self):
        # Tamper all nested digests to isolate the lineage proof.
        p=json.loads(self.after[0]);home=p["payload"]["base"];base=home["payload"]["base"]
        r=next(r for r in base["payload"]["receipts"] if "abstraction" in r)
        r["abstraction"]["decoder"][0][0]+=.01
        base["sha256"]=digest(base["payload"]);home["sha256"]=digest(home["payload"])
        blob,h=rehash(p)
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,role_snapshot=self.migrated.pin)


if __name__=="__main__":unittest.main()

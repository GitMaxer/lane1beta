"""Independent narrow hardening controls for RFC16; no learning policy changes."""
import unittest
import json
from dataclasses import replace
import numpy as np
from genome_homeostasis import HomeostaticGenome,PairedCredit,restore,VERIFY_WORLDS,AUDIT_PERIOD
from homeostasis_audit import alias_fixture,alias_world
from semantic_genome import digest
from semantic_atlas import _json

class RFC16HardeningTests(unittest.TestCase):
    def test_credit_public_domain_and_atomic_rejection(self):
        c=PairedCredit()
        for stratum in ("stable","volatile"):
            for i in range(5):
                for j in range(5):
                    c.observe(stratum,(i,j),.1)
                    self.assertTrue(np.isfinite(c.value(stratum,(i,j))))
        self.assertEqual(len(c.stats),52)
        before=c.payload()
        for s,cell in (("bad",(0,0)),("stable",(5,0)),("stable",(-1,0)),("stable",(True,0)),
                       ("stable",(1.,0)),("stable",(0,)),("stable",[0,0]),("stable",None)):
            with self.assertRaises(ValueError):c.observe(s,cell,.5)
            with self.assertRaises(ValueError):c.value(s,cell)
            self.assertEqual(c.payload(),before)
        for v in (float("nan"),float("inf"),2.,True,"1"):
            with self.assertRaises(ValueError):c.observe("stable",(0,0),v)
            self.assertEqual(c.payload(),before)

    @staticmethod
    def _certified():
        base,a,b,k,near=alias_fixture()
        m=HomeostaticGenome.from_genome(base,hot_index=False,extended=False)
        for j in range(12):
            s,bs,y=alias_world(base,f"verified-{j}",1801+j)
            m.observe(m.issue(s,bs),y)
        assert len(m.alias_state[k]["worlds"])==VERIFY_WORLDS
        alt=next(c.id for c in m.charts if near in c.genes)
        return base,m,a,b,k,alt

    @staticmethod
    def _drive(base,m,a,shadow,name,seed):
        # Explicit test-only resident schedule; actual issue and closed future
        # are unchanged. No hidden target or policy change in production.
        m.active=a;m.suspended=False
        original=m._select
        def select(cell):
            original(cell)  # creates the normal immutable policy decision
            return (a,shadow),a,False
        m._select=select
        try:
            s,bs,y=alias_world(base,name,seed)
            t=m.issue(s,bs)
            return t,m.observe(t,y)
        finally:
            del m._select

    def test_alias_overdue_next_actual_use_off_period(self):
        base,m,a,b,k,alt=self._certified()
        last=m.alias_state[k]["last_cursor"];audits=m.alias_state[k]["audits"]
        self.assertNotIn(k,m._plan((a,alt))[0])
        n=0
        while m.home_cursor+1-last<AUDIT_PERIOD or m.home_cursor%AUDIT_PERIOD==0:
            self._drive(base,m,a,alt,f"cold-{n}",1900+n);n+=1
        self.assertGreater(n,0)
        self.assertEqual(m.alias_state[k]["audits"],audits)
        self.assertEqual(m.alias_state[k]["last_cursor"],last)
        self.assertNotEqual(m.home_cursor%AUDIT_PERIOD,0)
        proof=m.proofs[k];m.proofs[k]=replace(proof,shift=tuple(v+.1 for v in proof.shift))
        t,r=self._drive(base,m,a,b,"overdue-corruption",1997)
        self.assertIn(b,t.residents);self.assertIn(k,r["alias_revoked"])
        self.assertTrue(m.alias_state[k]["revoked"])
        self.assertEqual(m.alias_state[k]["last_cursor"],m.home_cursor)
        self.assertLess(r["losses"][b],1e-20) # same issue fallback to original
        # Revoked alias never silently reactivates; original remains correct.
        _,r2=self._drive(base,m,a,b,"after-revoke",1999)
        self.assertEqual(r2["reconstructed_gene_rows"],0)
        self.assertLess(r2["losses"][b],1e-20)
        blob,h=m.checkpoint()
        self.assertTrue(restore(blob,expected_digest=h,role_snapshot=m.pin).alias_state[k]["revoked"])

    def test_legacy_cursor_absent_is_exact_then_audit_first_use(self):
        base,m,a,b,k,alt=self._certified()
        blob,h=m.checkpoint();p=json.loads(blob)
        state=next(r for key,r in p["payload"]["alias_state"] if key==k)
        state.pop("last_cursor");p["sha256"]=digest(p["payload"])
        old=_json(p);legacy=restore(old,expected_digest=p["sha256"],role_snapshot=m.pin)
        self.assertEqual(legacy.checkpoint(),(old,p["sha256"])) # no invented old metadata
        self.assertNotIn("last_cursor",legacy.alias_state[k])
        self.assertNotEqual(legacy.home_cursor%AUDIT_PERIOD,0)
        audits=legacy.alias_state[k]["audits"]
        _,r=self._drive(base,legacy,a,b,"legacy-first-use",2001)
        self.assertEqual(legacy.alias_state[k]["audits"],audits+1)
        self.assertEqual(legacy.alias_state[k]["last_cursor"],legacy.home_cursor)
        self.assertLess(r["losses"][b],1e-20)
        new,hh=legacy.checkpoint();self.assertEqual(restore(new,expected_digest=hh,role_snapshot=m.pin).checkpoint(),(new,hh))
        bad=json.loads(new);s=next(r for key,r in bad["payload"]["alias_state"] if key==k)
        for v in (True,0,legacy.home_cursor+1):
            s["last_cursor"]=v;bad["sha256"]=digest(bad["payload"])
            with self.assertRaises(ValueError):restore(_json(bad),expected_digest=bad["sha256"],role_snapshot=m.pin)

    def test_recent_use_does_not_force_extra_audit(self):
        base,m,a,b,k,alt=self._certified()
        # Establish known cursor in a legitimate scheduled audit using actual
        # absent worlds, then immediately use again off schedule.
        j=0
        while m.home_cursor%AUDIT_PERIOD:
            self._drive(base,m,a,alt,f"wait-{j}",2100+j);j+=1
        _,r=self._drive(base,m,a,b,"scheduled-audit",2199)
        last=m.alias_state[k]["last_cursor"];audits=m.alias_state[k]["audits"]
        self.assertEqual(last,m.home_cursor)
        self.assertNotEqual(m.home_cursor%AUDIT_PERIOD,0)
        _,r2=self._drive(base,m,a,b,"recent-use",2201)
        self.assertEqual(m.alias_state[k]["audits"],audits)
        self.assertEqual(m.alias_state[k]["last_cursor"],last)
        self.assertGreater(r2["reconstructed_gene_rows"],0)
        self.assertLess(r2["losses"][b],1e-20)

if __name__=="__main__":unittest.main()

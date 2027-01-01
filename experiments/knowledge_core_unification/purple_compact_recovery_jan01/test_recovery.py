import unittest
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.carrier import raw_cost
from .recovery import recover,RecoveryPolicy,certified_bounds,threshold_units
from .benchmark import setup
from .bounds_panel import raw_impossible,combined_impossible,exhaustion
from .strong_bounds_panel import threshold_case,metadata_case

class Recovery(unittest.TestCase):
    def pending(self,case='global',seed=22821,n=18):
        g,s,p,hot,new,raw,wire=setup('staged',seed,n,'mixed',case);cap=wire+32768;g.combined_budget=cap;old=g.issued
        ops=tuple(Write(report('obs-'+w,'blue',w,s[w],place=p[w]),None)for w in new);d=g.commit(g.prepare(old,ops));return g,d,old,raw,cap,new,p
    def test_integer_threshold_lower(self):
        self.assertEqual(threshold_units(5,1,3),4);self.assertEqual(threshold_units(6,1,3),4);self.assertEqual(threshold_units(7,1,2),7)
    def test_proved_raw_and_combined(self):
        r=raw_impossible(22823);self.assertEqual(r['result']['status'],'proved_raw_infeasible');self.assertEqual(r['flat']['status'],'issued');r=combined_impossible(22825);self.assertEqual(r['result']['status'],'proved_combined_infeasible');self.assertEqual(r['flat']['status'],'pending')
    def test_stronger_proof_components_audited(self):
        r=threshold_case(22861);self.assertLessEqual(r['basic_lower'],r['raw_cap']);self.assertGreater(r['strong_lower'],r['raw_cap']);self.assertTrue(r['result']['bounds']['full_source_inventory_audited']);self.assertGreater(r['result']['bounds']['audit_fact_reads'],0)
        r=metadata_case(22863);self.assertLess(r['source_exact'],r['combined_cap']);self.assertGreater(r['combined_lower'],r['combined_cap']);self.assertTrue(r['result']['bounds']['full_source_inventory_audited'])
    def test_feasible_exhaustion_not_proof(self):
        r=exhaustion(22827);self.assertEqual(r['time']['status'],'search_exhausted');self.assertEqual(r['checks']['status'],'search_exhausted');self.assertEqual(r['retry']['status'],'issued')
    def test_cap_stage_and_descriptor_pins(self):
        g,d,old,raw,cap,_,_=self.pending()
        for stages in (('global','local'),('unknown',),('context','context')):
            with self.assertRaises(ValueError):recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=stages)
        with self.assertRaisesRegex(ValueError,'cap mismatch'):recover(g,d,expected_cap=cap+1,expected_raw_cap=raw)
        with self.assertRaisesRegex(ValueError,'descriptor mismatch'):certified_bounds(g,d,{})
        self.assertIs(g.pending,d);self.assertIs(g.issued,old);self.assertFalse(old.current());self.assertEqual(g.combined_budget,cap)
    def test_default_does_not_authorize_context_or_global(self):
        g,d,old,raw,cap,_,_=self.pending('context',22831,18)
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,policy=RecoveryPolicy(local_trials=16));self.assertIn(r['status'],('bounded_family_exhausted','search_exhausted'));self.assertEqual([x['stage']for x in r['stages']],['local']);self.assertIs(g.pending,d)
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('context',));self.assertEqual(r['status'],'issued');self.assertEqual(r['stage'],'context');self.assertTrue(g.issued.current());self.assertEqual(g.combined_budget,cap);self.assertLessEqual(r['bounds']['raw_lower'],g.issued.memory.stats['structural_cost']);self.assertLessEqual(r['bounds']['combined_lower'],g.allocation()['combined'])
    def test_subset_trial_limit_is_exhaustion_not_proof(self):
        g,d,old,raw,cap,_,_=self.pending('local',22865,18)
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('local',),policy=RecoveryPolicy(local_trials=1));self.assertEqual(r['status'],'search_exhausted');self.assertIs(g.pending,d);self.assertFalse(old.current())
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('local',));self.assertEqual(r['status'],'issued');self.assertEqual(r['stage'],'local')
    def test_infeasibility_audit_rejects_corrupted_incidence(self):
        from ..purple_compact_walsh_jan01.benchmark import make
        from ..purple_compact_sole_jan01.carrier import CodecPolicy,raw_cost
        from ..purple_compact_sole_jan01.gate import initial_descriptors
        from ..purple_hkb_delta_issuance_jan01.issuance import Incidence
        from ..hkb.superposition import Slot
        from ..purple_compact_churn_jan01.gate import ChurnGate
        b,s,p,_=make(22867,6,'skew');base=CodecPolicy(('sense',),22867,'compact','sticky',32768,256<<10,128<<10);ds=initial_descriptors(b,Incidence(b),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));cap=raw_cost(ss,256,'hybrid')+256;g=ChurnGate(b,CodecPolicy(('sense',),22867,'compact','sticky',cap,256<<10,128<<10),1<<30);old=g.issued;w='datum-0000';ops=tuple(Write(report('obs-new-'+who,c,who,s[w],place=place),None)for who,place in (('spare',('lab','new-context',8)),('datum-0001',('lab','new-context',9)))for c in ('red','blue'));d=g.commit(g.prepare(old,ops))
        # Infeasibility claims require independently rebuilt live incidence.
        original=g.incidence.postings;g.incidence.postings={}
        try:
            with self.assertRaisesRegex(ValueError,'incidence audit mismatch'):recover(g,d,expected_cap=g.combined_budget,expected_raw_cap=cap,stages=('local',))
        finally:g.incidence.postings=original
        r=recover(g,d,expected_cap=g.combined_budget,expected_raw_cap=cap,stages=('local',));self.assertEqual(r['status'],'proved_raw_infeasible');self.assertTrue(r['bounds']['full_source_inventory_audited'])
    def test_explicit_domain_bridge_preserves_unrelated_pins(self):
        g,d,old,raw,cap,new,places=self.pending('global',22833,18)
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('context',));self.assertEqual(r['status'],'bounded_family_exhausted');self.assertIs(g.pending,d)
        r=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('context',),policy=RecoveryPolicy(domain_bridge=True));self.assertEqual(r['status'],'issued');self.assertEqual(r['stage'],'context');a=r['stages'][-1]['attempts'][-1];self.assertGreater(a['bridged_pages'],0);self.assertGreaterEqual(a['old_reused'],len(old.pages)-3);self.assertEqual(g.issued.read_batch((key(new[0],places[new[0]]),))[0][0],'recovered');self.assertLessEqual(r['bounds']['raw_lower'],sum(raw_cost(p.slots,p.width,p.geo)for p in g.issued.pages))
if __name__=='__main__':unittest.main()

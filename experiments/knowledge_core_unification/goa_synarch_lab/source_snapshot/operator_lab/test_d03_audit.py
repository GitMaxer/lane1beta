import unittest
from dataclasses import replace
from goa_api import *
from test_goa_api import fixture,req
from factored_count_demo import fixture as count_fixture,oracle
from factored_count_adapter import CountRequest,CountPurpose,dispatch_count,FactorizedBudget,PatternBudget,bind_hkb_read,core

class Audit(unittest.TestCase):
    def setUp(self):self.s=fixture()
    def test_positive_witness_cannot_verify_execution_or_write_flag(self):
        r=req(self.s,Task.LOOKUP,subject="a",target="b",roles=("rel",));o=dispatch(self.s,r)
        self.assertTrue(verify_positive_witness(self.s,r,o))
        for field in ("execution_permitted","authority_write_permitted"):
            self.assertFalse(verify_positive_witness(self.s,r,replace(o,**{field:True})))
        self.assertFalse(verify_positive_witness(self.s,r,replace(o,witnesses=(replace(o.witnesses[0],row_ids=("fake",)),))))
    def test_open_world_empty_scope_and_path(self):
        r=req(self.s,Task.LOOKUP,subject="a",target="b",roles=("rel",))
        x=dispatch(self.s,replace(r,context="absent"));self.assertEqual(x.status,"unknown");self.assertEqual(x.values,())
        x=dispatch(self.s,replace(r,context="absent",target=""));self.assertEqual(x.status,"observed_slot");self.assertEqual(x.values,())
        x=dispatch(self.s,replace(r,context="absent",task=Task.PATH,roles=("rel","rel")));self.assertEqual(x.status,"unknown")
        self.assertEqual(dispatch(self.s,replace(r,target="b"),Budget(rows=1)).status,"unresolved")
    def test_exact_lookup_duplicate_witness_and_conflict(self):
        s=replace(self.s,facts=self.s.facts+(Fact("duplicate-source-row","ctx","a","rel","b",True,"src"),))
        r=req(s,Task.LOOKUP,subject="a",target="b",roles=("rel",));o=dispatch(s,r)
        self.assertEqual(o.values,("b",));self.assertEqual(len(o.witnesses[0].row_ids),2)
        self.assertFalse(verify_positive_witness(s,r,replace(o,witnesses=(replace(o.witnesses[0],row_ids=(o.witnesses[0].row_ids[0],)),))))
        s2=replace(s,facts=s.facts+(Fact("contr","ctx","a","rel","b",False,"src2"),))
        r2=replace(r,version=s2.version);self.assertEqual(dispatch(s2,r2).status,"conflict")
        self.assertEqual(dispatch(s2,replace(r2,task=Task.PATH,roles=("rel","rel"),target="c")).status,"unknown")
    def test_zero_search_cap_does_not_claim_group(self):
        r=req(self.s,Task.CLIQUE,roles=("compat",),candidates=tuple("abcde"));o=dispatch(self.s,r,Budget(states=0))
        self.assertEqual(o.status,"unresolved");self.assertEqual(o.values,());self.assertFalse(o.complete);self.assertFalse(verify_group_receipt(self.s,r,o))
    def test_membership_not_optimality_verification(self):
        r=req(self.s,Task.CLIQUE,roles=("compat",),candidates=tuple("abcde"));o=dispatch(self.s,r,Budget(states=1))
        self.assertTrue(verify_group_receipt(self.s,r,o))
        # Membership receipt can legally verify a singleton; cannot certify maximum.
        self.assertFalse(o.complete);self.assertEqual(len(o.values),1)
        self.assertGreater(len(dispatch(self.s,r).values),len(o.values))
    def test_proposal_forged_malformed_duplicate_and_bool(self):
        r=req(self.s,Task.CLIQUE,roles=("compat",),candidates=tuple("abcde"));o=dispatch(self.s,r)
        policy=SourcePolicy("epoch",(("s1","r1"),("s2","r2")))
        a=Observation("s1",r.owner,r.version,r.context,r.case_id,"compat","a","b","epoch",P);b=replace(a,source="s2")
        good=ProposedPair("a","b",P,(a,b))
        for pairs in [(replace(good,observations=()),),(replace(good,observations=(a,a)),),(replace(good,observations=(a,replace(b,value=True))),),(replace(good,observations=(a,replace(b,case_id="wrong"))),),(replace(good,observations=(a,replace(b,epoch="old"))),),(replace(good,observations=(a,replace(b,source="forged"))),),(good,good)]:
            p=Proposal(r.scope(),digest(asdict(policy)),pairs)
            self.assertFalse(verify_group_receipt(self.s,r,o,p,policy))
            self.assertEqual(dispatch(self.s,r,proposal=p,policy=policy).status,"refused")
    def test_sensor_fault_keeps_partial_proposal_and_cost(self):
        r=req(self.s,Task.OBSERVE,roles=("compat",),candidates=tuple("abcde"));p=SourcePolicy("epoch",(("s1","r1"),("s2","r2")))
        calls=[]
        def sensor(source,r,x,y):
            calls.append(source)
            if len(calls)==4:raise RuntimeError("opaque external error")
            return Observation(source,r.owner,r.version,r.context,r.case_id,r.roles[0],x,y,"epoch",P)
        o=dispatch(self.s,r,Budget(measurements=4),policy=p,measure=sensor,sources=("s1","s2"))
        self.assertEqual(o.status,"proposal_only");self.assertEqual(o.reason,"sensor_error");self.assertEqual(len(o.proposed),1)
        self.assertEqual(dict(o.work)["measurements"],4);self.assertEqual(o.attempts[-1].status,"sensor_error")
        self.assertFalse(o.authority_write_permitted)
    def test_geometry_scope_and_zero_budget(self):
        r=req(self.s,Task.RANK,candidates=("a","b"));c=Chart(r.binding(),(("a",0.),("b",1.)),"chart")
        self.assertEqual(dispatch(self.s,r,Budget(rank_ops=1),chart=c).status,"unresolved")
        for t in (replace(r,context="else"),replace(r,candidates=("b","a")),replace(r,case_id="other"),replace(r,version="old")):
            self.assertEqual(dispatch(self.s,t,chart=c).status,"refused")
    def test_count_duplicate_rows_not_duplicate_assignment(self):
        w,p,sep=count_fixture("triangle",4)
        w2=w.revise(add=(replace(w.facts[0],key="duplicate"),));p2=replace(p,generation=w2.version,scope_version=w2.scope_versions[p.context])
        old=oracle(w,p);new=oracle(w2,p2);self.assertEqual(len(old),len(new));self.assertEqual(set(old),set(new))
        q=CountRequest(p2,sep,CountPurpose.ALL)
        r=dispatch_count(bind_hkb_read(core.read),w2,q,expected_owner="detached",work_budget=200000,limits=FactorizedBudget(),method="separator",qualification="full_cartesian")
        self.assertTrue(r.expansion_independently_verified)
        self.assertEqual({z.subjects:z.atom_edge_ids for z in r.expanded_patterns},new)
    def test_count_zero_observed_not_negative_or_global(self):
        w,p,sep=count_fixture("triangle",4)
        w2=w.revise(retract=tuple(f.key for f in w.facts if f.role=="ab"));p2=replace(p,generation=w2.version,scope_version=w2.scope_versions[p.context])
        q=CountRequest(p2,sep,CountPurpose.COUNT)
        r=dispatch_count(bind_hkb_read(core.read),w2,q,expected_owner="detached",work_budget=200000,limits=FactorizedBudget(),method="separator",qualification="full_cartesian")
        self.assertTrue(r.count_independently_verified);self.assertEqual(r.pattern_count,0)
        self.assertFalse(r.global_fact_completeness);self.assertFalse(r.logical_proof);self.assertFalse(r.write_permitted)
        r2=dispatch_count(bind_hkb_read(core.read),w2,q,expected_owner="detached",work_budget=4,limits=FactorizedBudget(),method="separator",qualification="full_cartesian")
        self.assertIsNone(r2.pattern_count);self.assertFalse(r2.count_independently_verified)
if __name__=="__main__":unittest.main()

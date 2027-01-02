import unittest,itertools
from dataclasses import replace
from goa_api import *
from group_solver import feasible,objective

def fixture():
    es=tuple((v,"A") for v in "abcdef")
    roles=(Role("rel","A","A"),Role("compat","A","A",True),Role("other","A","A"))
    fs=[]
    def f(i,j,role,positive=True,ctx="ctx"):
        fs.append(Fact(str(len(fs)),ctx,i,role,j,positive,"src"))
    f("a","b","rel");f("b","c","rel");f("a","d","rel");f("d","e","rel");f("d","e","rel",False)
    for i,j in itertools.combinations("abcde",2):
        if (i,j) not in (("a","b"),("a","c")):f(i,j,"compat")
    f("a","f","compat",False);f("b","f","compat",True);f("b","f","compat",False)
    f("a","e","rel",ctx="otherctx")
    return Snapshot("owner",es,roles,tuple(fs))

def req(s,task,**kwargs):return Request(s.owner,s.version,"ctx","case",task,**kwargs)

class APITests(unittest.TestCase):
    def setUp(self):self.s=fixture()
    def test_exact_lookup_unknown_negative_conflict_and_scope(self):
        for target,status in [("b","positive"),("f","unknown"),("e","unknown")]:
            r=req(self.s,Task.LOOKUP,subject="a",target=target,roles=("rel",));o=dispatch(self.s,r)
            self.assertEqual(o.status,status)
            if status=="positive":self.assertTrue(verify_positive_witness(self.s,r,o))
        r=req(self.s,Task.LOOKUP,subject="a",target="f",roles=("compat",));self.assertEqual(dispatch(self.s,r).status,"negative")
        r=req(self.s,Task.LOOKUP,subject="b",target="f",roles=("compat",));self.assertEqual(dispatch(self.s,r).status,"conflict")
    def test_typed_path_witness_and_cap(self):
        r=req(self.s,Task.PATH,subject="a",target="c",roles=("rel","rel"));o=dispatch(self.s,r)
        self.assertEqual(o.status,"positive_witness");self.assertTrue(verify_positive_witness(self.s,r,o))
        self.assertFalse(verify_positive_witness(self.s,r,replace(o,witnesses=o.witnesses[:1])))
        self.assertEqual(dispatch(self.s,replace(r,target="e")).status,"unknown")
        q=dispatch(self.s,r,Budget(lookups=1));self.assertEqual(q.status,"unresolved");self.assertFalse(q.complete)
        self.assertEqual(dispatch(self.s,r,Budget(rows=0)).status,"unresolved")
    def test_group_semantics_and_independent_oracle(self):
        for task,m in [(Task.CLIQUE,"clique"),(Task.PLEX,"plex2"),(Task.QUASI,"quasi80")]:
            r=req(self.s,task,roles=("compat",),candidates=tuple("abcdef"));o=dispatch(self.s,r)
            self.assertTrue(o.complete);self.assertTrue(verify_group_receipt(self.s,r,o))
            best=();bm=0
            for n in range(1,7):
                for g in itertools.combinations(range(6),n):
                    ps=[("abcdef"[i],"abcdef"[j]) for i,j in itertools.combinations(g,2)]
                    if any(k in (("a","f"),("b","f")) for k in ps):continue
                    missing=[k for k in ps if k in (("a","b"),("a","c")) or "f" in k]
                    deg=max(sum("abcdef"[i] in k for k in missing) for i in g)
                    if feasible(m,n,len(missing),deg) and objective(g,len(missing))>objective(best,bm):best,bm=g,len(missing)
            self.assertEqual(o.values,tuple("abcdef"[i] for i in best))
            if task==Task.QUASI:self.assertEqual(o.status,"hypothesis");self.assertFalse(verify_group_receipt(self.s,r,replace(o,status="observed_pairwise")))
    def test_group_caps(self):
        r=req(self.s,Task.CLIQUE,roles=("compat",),candidates=tuple("abcde"))
        o=dispatch(self.s,r,Budget(states=1));self.assertFalse(o.complete);self.assertEqual(o.status,"bounded_observed_pairwise");self.assertTrue(verify_group_receipt(self.s,r,o))
        o=dispatch(self.s,r,Budget(pairs=1));self.assertFalse(o.complete);self.assertEqual(o.status,"unresolved")
        for k,v in o.work:self.assertLessEqual(v,getattr(Budget(pairs=1),k))
    def test_chart_confinement(self):
        r=req(self.s,Task.RANK,candidates=("a","c","e"))
        c=Chart(r.binding(),(("a",5),("c",1),("e",2)),"chart")
        o=dispatch(self.s,r,chart=c);self.assertEqual(o.values,("c","e","a"));self.assertEqual(o.status,"candidate_only")
        self.assertEqual(dispatch(self.s,replace(r,case_id="wrong"),chart=c).status,"refused")
        self.assertEqual(dispatch(self.s,r,chart=replace(c,scores=(("a",1),))).status,"refused")
        self.assertEqual(dispatch(self.s,r,chart=replace(c,scores=(("a",float("nan")),("c",1),("e",2)))).status,"refused")
        self.assertEqual(dispatch(self.s,req(self.s,Task.LOOKUP,subject="a",target="b",roles=("rel",)),chart=c).status,"refused")
    def test_revision_and_wrong_type(self):
        r=req(self.s,Task.LOOKUP,subject="a",target="b",roles=("rel",))
        self.assertEqual(dispatch(replace(self.s,revision="v2"),r).status,"refused")
        self.assertEqual(dispatch(self.s,replace(r,owner="other")).status,"refused")
        self.assertEqual(dispatch(self.s,req(self.s,Task.CLIQUE,roles=("rel",),candidates=("a","b"))).status,"refused")
        self.assertEqual(dispatch(self.s,replace(r,roles=("fake",))).status,"refused")
    def test_proposal_and_freshness_aliased(self):
        r=req(self.s,Task.OBSERVE,roles=("compat",),candidates=tuple("abcde"))
        policy=SourcePolicy("epoch",(("s1","root1"),("s2","root2")))
        calls=[]
        def sensor(source,r,x,y):
            calls.append((source,x,y));return Observation(source,r.owner,r.version,r.context,r.case_id,r.roles[0],x,y,"epoch",P)
        o=dispatch(self.s,r,Budget(measurements=4),policy=policy,measure=sensor,sources=("s1","s2"))
        self.assertEqual(len(calls),4);self.assertEqual(o.status,"proposal_only");self.assertEqual(len(o.proposed),2)
        q=replace(r,task=Task.CLIQUE);g=dispatch(self.s,q,proposal=o.proposal,policy=policy)
        self.assertEqual(g.status,"proposal_supported");self.assertEqual(len(g.values),5);self.assertTrue(verify_group_receipt(self.s,q,g,o.proposal,policy))
        self.assertFalse(verify_group_receipt(self.s,q,replace(g,status="observed_pairwise"),o.proposal,policy))
        self.assertEqual(dispatch(self.s,q).status,"observed_pairwise");self.assertEqual(len(dispatch(self.s,q).values),4)
        l=req(self.s,Task.LOOKUP,subject="a",target="b",roles=("compat",))
        self.assertEqual(dispatch(self.s,l,proposal=o.proposal,policy=policy).status,"refused")
        self.assertEqual(dispatch(self.s,replace(q,case_id="wrong"),proposal=o.proposal,policy=policy).status,"refused")
        self.assertEqual(dispatch(self.s,q,proposal=o.proposal,policy=replace(policy,epoch="next")).status,"refused")
        alias=SourcePolicy("epoch",(("s1","root1"),("s2","root1")))
        n=len(calls);self.assertEqual(dispatch(self.s,r,policy=alias,measure=sensor,sources=("s1","s2")).status,"refused");self.assertEqual(len(calls),n)
        stale=lambda *args:replace(sensor(*args),epoch="old")
        o=dispatch(self.s,r,Budget(measurements=4),policy=policy,measure=stale,sources=("s1","s2"));self.assertEqual(o.proposed,())
    def test_common_source_not_truth(self):
        # Distinct declared roots can share hidden fault: common false response is proposal only.
        r=req(self.s,Task.OBSERVE,roles=("compat",),candidates=tuple("abcde"))
        p=SourcePolicy("epoch",(("s1","r1"),("s2","r2")))
        def shared(source,r,x,y):return Observation(source,r.owner,r.version,r.context,r.case_id,r.roles[0],x,y,"epoch",P)
        o=dispatch(self.s,r,policy=p,measure=shared,sources=("s1","s2"))
        self.assertTrue(o.proposed);self.assertFalse(o.authority_write_permitted)
        self.assertEqual(dispatch(self.s,replace(r,task=Task.CLIQUE),policy=p,proposal=o.proposal).status,"proposal_supported")
    def test_wrong_sensor_request_and_budget(self):
        r=req(self.s,Task.OBSERVE,roles=("compat",),candidates=tuple("abcde"));p=SourcePolicy("epoch",(("s1","r1"),("s2","r2")))
        calls=[]
        def wrong(source,r,x,y):
            calls.append(1);return Observation(source,r.owner,r.version,"wrong",r.case_id,r.roles[0],x,y,"epoch",P)
        o=dispatch(self.s,r,Budget(measurements=3),policy=p,measure=wrong,sources=("s1","s2"))
        self.assertEqual(len(calls),2);self.assertEqual(o.proposed,())
    def test_functional_conflict_all_endpoints(self):
        s=Snapshot("o",(("a","A"),("b","A"),("c","A")),(Role("r","A","A",functional=True),),(Fact("1","ctx","a","r","b",True,"s"),Fact("2","ctx","a","r","c",True,"s2")))
        r=req(s,Task.LOOKUP,subject="a",target="b",roles=("r",))
        self.assertEqual(dispatch(s,r).status,"map_conflict")
        self.assertEqual(dispatch(s,replace(r,task=Task.PATH)).status,"map_conflict")
    def test_authority_immutable(self):
        with self.assertRaises((AttributeError,TypeError)):self.s.facts+=()
        with self.assertRaises(TypeError):self.s._index[("ctx","a","rel")]=()
        with self.assertRaises(ValueError):Snapshot("o",list(self.s.entities),self.s.roles,self.s.facts)
if __name__=="__main__":unittest.main()

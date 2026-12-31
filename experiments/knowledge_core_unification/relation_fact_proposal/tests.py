"""Independent actual source/BPE + detached sensory-vector fixture tests.
No native Flat owner or runtime hooks; actual GPT2 tokenizer and Registry class.
"""
import json,unittest,copy,concurrent.futures,resource
from pathlib import Path
from ziwago.app import tokenizer
ROOT=Path(".")
ASSETS=ROOT/"native_pilot/assets_preflight/data/gpt2"
def fixture_assets():
    req(source_sha(ASSETS/"vocab.json")=="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"and source_sha(ASSETS/"merges.txt")=="1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5","public BPE assets")
    tokenizer._init_bpe_worker(str(ASSETS/"vocab.json"),str(ASSETS/"merges.txt"))
class FixtureCore:
    def __init__(self):
        self.vocab,self.merges,self.cache=tokenizer._worker_bpe_state()
        self._id_to_token_raw={v:k for k,v in self.vocab.items()};self.sensory_calls=[]
    def encode_text(self,text):
        return [t for p in tokenizer._GPT2_PAT.findall(" "+text.strip())for t in tokenizer._bpe_encode_piece(p,self.vocab,self.merges,self.cache)]
    def get_vec64(self,t):
        self.sensory_calls.append(t)
        gen=torch.Generator().manual_seed(9713+t)
        return torch.randn(64,generator=gen,dtype=torch.float32)
def occ(sid,raw,s,revision=0):
    return LiteralOccurrence(rp.SCOPE,sid,revision,sid+":"+s.role+":"+str(s.start),raw,s.start,s.end,s.role,"place"if s.role=="context"else"person",s.literal)
def facts(witnesses=None):
    if witnesses is None:witnesses=rp.observed_facts()
    fs=Registry();obs=[]
    for f in witnesses:
        r=tuple(occ(f.source_id,f.raw,s)for s in (f.giver,f.receiver,f.context))
        for a in r:fs.add(a)
        obs.append(FactObservation(f.source_id,f.group,*r))
    reg=FactSlotRegistry(fs)
    for o in obs:reg.observe(o)
    return reg,obs
def queries():
    decl={q.source_id:q for q in rp.source_panel()};reg=Registry();allr={}
    for q in decl.values():
        a,b=occ(q.source_id,q.raw,q.cue),occ(q.source_id,q.raw,q.context)
        reg.add(a);reg.add(b);allr[q.source_id]=(a,b)
    return decl,reg,allr
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.set_num_interop_threads(1);fixture_assets()
    def setUp(self):
        self.core=FixtureCore();self.f,self.obs=facts();self.decl,self.r,self.rs=queries()
    def scope(self,key,reg=None,receipt=None,ids=None):
        d=self.decl[key];a,b=self.rs[key]if receipt is None else receipt
        if ids is None:ids=self.core.encode_text(d.prompt)
        return SourceScope(self.core,d,a,b,self.r,self.f if reg is None else reg,ids,tokenizer._GPT2_BYTE_DECODER,self.decl)
    def proposal(self,s,mode="fact",kind="whole",raw=None):
        if raw is None:raw=torch.linspace(-1,1,64)
        ids=s.ids if kind=="whole"else s._spans["context"]
        c=s.capture_clause(self.core,ids,raw);return s.propose(self.core,c,raw,mode)
    def test_inventory_and_stable_geometry(self):
        rows=[];anchors={};res={};n=defaultdict(int)
        for k,d in self.decl.items():
            s=self.scope(k);p=self.proposal(s)
            if d.split in ("train","held_wrapper","held_inverse_combo"):
                self.assertIsNotNone(p);self.assertEqual(p.slot_permit.slot,(d.key,d.context.literal,"partner"));self.assertFalse(p.authority);self.assertFalse(p.execution_permitted)
                self.assertEqual(set(vars(p.slot_permit)),{"slot","status","evidence_digest","fact_epoch","fact_source_epoch","query_source_epoch","authority","execution_permitted"})
                self.assertTrue(s.validate_current(self.core,p))
                if d.key in anchors:self.assertTrue(torch.equal(anchors[d.key],p.anchor64))
                else:anchors[d.key]=p.anchor64.clone()
                k2=(d.key,d.context.literal);res[k2]=p.context_residual64.clone()
                self.assertFalse(any(t not in s._spans[d.cue.role]+s._spans["context"]for t in self.core.sensory_calls[-len(s._spans[d.cue.role]+s._spans["context"]):]))
                x=torch.linspace(1.,2.,64);off,applied=mix_native(x,p.context_residual64,"off");self.assertIs(off,x);self.assertFalse(applied)
                y,on=mix_native(x,p.context_residual64,"context");z,sh=mix_native(x,p.context_residual64,"sham")
                self.assertTrue(on and sh);self.assertAlmostEqual(float(y.norm()),float(x.norm()),places=5);self.assertAlmostEqual(float(z.norm()),float(x.norm()),places=5);self.assertAlmostEqual(float(torch.dot(F.normalize(y,dim=0),F.normalize(x,dim=0))),math.cos(ANGLE),places=6);self.assertAlmostEqual(float(torch.dot(F.normalize(z,dim=0),F.normalize(x,dim=0))),math.cos(ANGLE),places=6)
                n["positive"]+=1
                rows.append(dict(source=k,slot=p.slot_permit.slot,anchor_sha=td(p.anchor64),context_sha=td(p.context_residual64),source_ids=s.ids,span_ids=s._spans,ctx_cos=float(torch.dot(F.normalize(y,dim=0),F.normalize(x,dim=0))),sham_cos=float(torch.dot(F.normalize(z,dim=0),F.normalize(x,dim=0)))))
            else:
                self.assertIsNone(p);n[s.last_reason]+=1
            s.close()
        self.assertEqual(n["positive"],40);self.assertEqual(n["NO_CURRENT_SOURCE"],12);self.assertEqual(n["CONFLICT"],1);self.assertEqual(n["UNKNOWN"],1)
        self.assertEqual(len(anchors),8)
        distinct=[float(torch.dot(res[(k,"north archive")],res[(k,"east archive")]))for k in anchors]
        self.assertTrue(all(x<.999 for x in distinct))
        print("INVENTORY",json.dumps(dict(counts=n,stable_anchor_keys=len(anchors),context_pair_cosines=distinct,rows=rows),sort_keys=True,separators=(",",":")))
    def test_context_only_clause_and_original_source_gate(self):
        s=self.scope("train-0-0-giver-0");before=len(self.core.sensory_calls);self.assertIsNone(self.proposal(s,kind="context"));self.assertEqual(s.last_reason,"NO_ACTUAL_CUE_CLAUSE");self.assertEqual(len(self.core.sensory_calls),before)
        q=torch.ones(64);c=s.capture_clause(self.core,s.ids,q);self.assertIsNone(s.propose(self.core,copy.copy(c),q));self.assertIsNone(s.propose(self.core,c,q.clone()));q[0]+=1;self.assertIsNone(s.propose(self.core,c,q));s.close()
        a,b=self.rs["train-0-0-giver-0"];_,wrong=self.rs["train-1-0-giver-0"];s=self.scope("train-0-0-giver-0",receipt=(a,wrong));self.assertIsNone(self.proposal(s));s.close()
        self.assertRaises(ValueError,self.scope,"train-0-0-giver-0",None,None,[1,2])
    def test_selected_identity_mutation_and_revocation(self):
        s=self.scope("train-0-0-giver-0");p=self.proposal(s);q=torch.ones(64);s.bind_selected(self.core,p,q)
        self.assertIs(s.resolve_selected(self.core,q),p);self.assertIsNone(s.resolve_selected(self.core,q.clone()));self.assertFalse(s.validate_current(self.core,copy.copy(p)))
        foreign=FixtureCore();self.assertIsNone(s.resolve_selected(foreign,q));self.assertFalse(s.validate_current(foreign,p))
        with concurrent.futures.ThreadPoolExecutor(1)as ex:self.assertFalse(ex.submit(s.validate_current,self.core,p).result())
        q[0]=2;self.assertIsNone(s.resolve_selected(self.core,q));q[0]=1;self.assertIs(s.resolve_selected(self.core,q),p)
        self.f.sources.revoke(self.obs[0].giver.occurrence_id);self.assertFalse(s.validate_current(self.core,p));self.assertIsNone(s.resolve_selected(self.core,q));s.close()
        s=self.scope("train-0-1-giver-0");p=self.proposal(s);self.r.revoke(self.rs["train-0-1-giver-0"][1].occurrence_id);self.assertFalse(s.validate_current(self.core,p));s.close()
    def test_conflict_and_source_only_no_fact_access(self):
        for k in ("neg-conflicting-relation","neg-missing-relation"):
            s=self.scope(k);before=len(self.core.sensory_calls);self.assertIsNone(self.proposal(s));self.assertEqual(len(self.core.sensory_calls),before)
            self.f.qualify=lambda *_:(_ for _ in ()).throw(AssertionError("source-only fact leak"))
            p=self.proposal(s,"source_only");self.assertIsNotNone(p);self.assertIsNone(p.slot_permit);self.assertEqual(p.slot_status,"NOT_REQUESTED");self.assertTrue(s.validate_current(self.core,p))
            del self.f.qualify;s.close()
    def test_fact_counterfactual_no_partner_leak(self):
        alt=[]
        for w in rp.observed_facts():
            if w.context.literal in rp.CONTEXTS:alt.append(rp.observed_fact(w.source_id,w.group,w.giver.literal,w.receiver.literal,rp.CONTEXTS[1-rp.CONTEXTS.index(w.context.literal)],int(w.source_id[-1])))
            else:alt.append(w)
        other,_=facts(alt);n=0
        for k,d in self.decl.items():
            if d.split not in ("train","held_wrapper","held_inverse_combo"):continue
            a=self.scope(k);b=self.scope(k,other);p=self.proposal(a);q=self.proposal(b)
            self.assertEqual(p.slot_permit.slot,q.slot_permit.slot);self.assertNotEqual(p.slot_permit.evidence_digest,q.slot_permit.evidence_digest);self.assertTrue(torch.equal(p.anchor64,q.anchor64));self.assertTrue(torch.equal(p.context_residual64,q.context_residual64));a.close();b.close();n+=1
        self.assertEqual(n,40)
    def test_independent_groups_and_current_conflict(self):
        f,obs=facts(rp.observed_facts()[:1]);s=self.scope("train-0-0-giver-0",f);self.assertIsNone(self.proposal(s));self.assertEqual(s.last_reason,"INSUFFICIENT");self.assertFalse(f.observe(obs[0]));self.assertIsNone(self.proposal(s));s.close()
        duplicate=FactObservation("fake-new-group","invented-group",*obs[0].receipts);self.assertRaises(ValueError,f.observe,duplicate)
        # One contradictory actual negative observation with same partner denies.
        w=rp.observed_fact("neg-independent","neg-source","Mia","Ada","north archive",0);rs=tuple(occ(w.source_id,w.raw,x)for x in(w.giver,w.receiver,w.context))
        for r in rs:self.f.sources.add(r)
        self.f.observe(FactObservation("neg-independent","neg-source",*rs,status="negative"))
        s=self.scope("train-0-0-giver-0");self.assertIsNone(self.proposal(s));self.assertEqual(s.last_reason,"CONFLICT");s.close()
    def test_wrapper_raw_variation_and_zero_clause(self):
        a=self.scope("train-0-0-giver-0");b=self.scope("held-0-0-giver")
        p=self.proposal(a,raw=torch.linspace(-1,1,64));q=self.proposal(b,raw=torch.linspace(1,-1,64))
        self.assertTrue(torch.equal(p.anchor64,q.anchor64));self.assertTrue(torch.equal(p.context_residual64[:56],q.context_residual64[:56]))
        self.assertGreater(float(torch.dot(p.context_residual64,q.context_residual64)),.97)
        z=torch.zeros(64);self.assertIsNone(a.capture_clause(self.core,a.ids,z));self.assertIsNone(a.propose(self.core,None,z));a.close();b.close()
    def test_common_transport_degeneracy_and_mutation(self):
        s=self.scope("train-0-0-giver-0");p=self.proposal(s)
        a=p.context_residual64.clone()
        for mode in("context","sham"):
            y,ok=mix_native(a,a,mode);self.assertIs(y,a);self.assertFalse(ok)
        p.anchor64[0]+=1;self.assertFalse(s.validate_current(self.core,p));s.close()
if __name__=="__main__":
    result=unittest.main(exit=False,verbosity=2)
    print("RESOURCE",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    raise SystemExit(0 if result.result.wasSuccessful()else 1)

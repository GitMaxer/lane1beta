"""Pure bounded input and owner/source controls; actual GPT2 source scope fixture."""
import os,unittest,threading
from pathlib import Path
from ziwago.app import tokenizer
from proposal import SourceScope,LiteralOccurrence,Registry,FactSlotRegistry,FactObservation,rp,source_sha
from source_fallback_hardened import retain_ordered_cue,HardenedFallbackRetention

class Core:
    def __init__(self):
        self.vocab,self.merges,self.cache=tokenizer._worker_bpe_state()
        self._id_to_token_raw={v:k for k,v in self.vocab.items()}
    def encode_text(self,text):
        return [t for p in tokenizer._GPT2_PAT.findall(" "+text.strip()) for t in tokenizer._bpe_encode_piece(p,self.vocab,self.merges,self.cache)]

def occurrence(sid,raw,s):
    return LiteralOccurrence(rp.SCOPE,sid,0,sid+":"+s.role+":"+str(s.start),raw,s.start,s.end,s.role,
             "place" if s.role=="context" else "person",s.literal)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets=Path(os.environ["ORANGE_BPE_ASSETS"])
        assert source_sha(assets/"vocab.json")=="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
        assert source_sha(assets/"merges.txt")=="1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
        tokenizer._init_bpe_worker(str(assets/"vocab.json"),str(assets/"merges.txt"))
    def setUp(self):
        self.core=Core();self.facts=Registry();self.fr=FactSlotRegistry(self.facts)
        for w in rp.observed_facts():
            rr=tuple(occurrence(w.source_id,w.raw,s) for s in (w.giver,w.receiver,w.context))
            for r in rr:self.facts.add(r)
            self.fr.observe(FactObservation(w.source_id,w.group,*rr))
        self.decl={q.source_id:q for q in rp.source_panel()}
        self.q=self.decl["train-0-0-giver-0"];self.qr=Registry()
        rr=tuple(occurrence(self.q.source_id,self.q.raw,s) for s in (self.q.cue,self.q.context))
        for r in rr:self.qr.add(r)
        self.s=SourceScope(self.core,self.q,*rr,self.qr,self.fr,self.core.encode_text(self.q.prompt),
                 tokenizer._GPT2_BYTE_DECODER,self.decl)
        self.full=self.s.ids
        cue=self.s._spans[self.s.cue.role]
        self.filtered=tuple(t for t in self.full if t not in cue)
    def tearDown(self):
        self.s.close()
    def test_strict_ids(self):
        for args in [([1,2],[True],[2]),([1,2],[1],[2.0]),([1,2],(1,)*1025,[2]),([1,2],iter([1]),[2]),([1,2],[1],[50256])]:
            with self.assertRaises(ValueError):retain_ordered_cue(*args)
        self.assertEqual(retain_ordered_cue([1,2,3],[1,3],[2]),((1,2,3),(1,)))
        self.assertIsNone(retain_ordered_cue([1,2,1],[2],[1]))
    def test_fact_and_source_only(self):
        h=HardenedFallbackRetention(self.s,self.core,"fact")
        a=h(self.core,self.q.raw.decode(),self.full,self.filtered)
        self.assertEqual(a.reason,"retained_observed_cue");self.assertTrue(a.added_positions)
        h=HardenedFallbackRetention(self.s,self.core,"source_only")
        orig=self.fr.qualify
        self.fr.qualify=lambda *a:(_ for _ in ()).throw(AssertionError("fact lookup"))
        try:self.assertEqual(a,h(self.core,self.q.raw.decode(),self.full,self.filtered))
        finally:self.fr.qualify=orig
        self.qr.revoke(self.s.cue.occurrence_id)
        self.assertEqual(h(self.core,self.q.raw.decode(),self.full,self.filtered).effective,self.filtered)
    def test_owner_policy_and_closed(self):
        with self.assertRaises(ValueError):HardenedFallbackRetention(self.s,self.core,"unknown")
        with self.assertRaises(ValueError):HardenedFallbackRetention(self.s,Core())
        with self.assertRaises(TypeError):HardenedFallbackRetention(object(),self.core)
        h=HardenedFallbackRetention(self.s,self.core)
        with self.assertRaises(ValueError):h(Core(),self.q.raw.decode(),self.full,self.filtered)
        errors=[]
        def foreign():
            try:h(self.core,self.q.raw.decode(),self.full,self.filtered)
            except ValueError as ex:errors.append(str(ex))
        thread=threading.Thread(target=foreign);thread.start();thread.join()
        self.assertEqual(len(errors),1)
        self.s.close()
        with self.assertRaises(ValueError):h(self.core,self.q.raw.decode(),self.full,self.filtered)

if __name__=="__main__":unittest.main()

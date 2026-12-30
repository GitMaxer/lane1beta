import os,unittest,dataclasses,threading,asyncio
from pathlib import Path
from ingress import TypedIngress,compiler,tg,ib
from scope_benchmark import build


def span(raw,literal,start=0):
    p=raw.index(literal,start);return tg.Span(p,p+len(literal))
def witnessed(binding,sid,wrapper,bare='entity[id1] name[Ána] giver 12 kg warning archive route',prior=None,rev=0):
    raw=wrapper.replace('BODY',bare).encode();identity=span(raw,'Ána'.encode());role=span(raw,b'giver',identity.end);number=span(raw,b'12',role.end);warning=span(raw,b'warning',number.end);context=span(raw,b'archive',warning.end);path=span(raw,b'route',context.end);obs=tg.Observation(sid,rev,raw,identity,(tg.AField('mass',number,0,100,'kg'),),(tg.BField('pragmatics','warning',True,warning),),role,(context,),(path,));pin=binding.register(sid,rev,'independent-group',raw,prior);return obs,pin

class IngressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpe=compiler.BPE(Path(os.environ['LANE_TOKENIZER']),Path(os.environ['LANE_GPT2_DIR'])/'vocab.json',Path(os.environ['LANE_GPT2_DIR'])/'merges.txt');cls.scope=build()
    def setUp(self):self.bind=ib.IdentityBinding();self.ingress=TypedIngress(self.bind,self.scope,self.bpe)
    def make(self,obs):
        ids=self.bpe.encode(obs.raw);stock=(ids[0],) if ids.count(ids[0])==1 else ()
        return ids,stock
    def test_exact_unicode_bpe_matched_and_stock(self):
        o,p=witnessed(self.bind,'s1','confirmed: BODY.');ids,stock=self.make(o)
        s,a,z=[self.ingress.plan(o,p,ids,stock,mode=mode)for mode in ('stock','preserve','sham')]
        self.assertEqual(s.chosen_ids,stock);self.assertEqual(a.dose_status,'qualified');self.assertEqual(len(a.added_sites),len(z.added_sites));self.assertTrue(set(a.added_sites).issubset(a.protected_sites));self.assertTrue(set(z.added_sites).isdisjoint(a.protected_sites));self.assertFalse(a.authority or a.execution_permitted)
        self.assertEqual([x.scope_status for x in a.literal_spans],['unknown_scope']*2);self.assertEqual(a.literal_spans[0].raw,'Ána'.encode());self.assertTrue(self.ingress.current(a,o,p,ids,stock))
    def test_nonassertive_preserved_but_not_authorized(self):
        for sid,wrap,want in [('s1','not that BODY;','scope_withheld'),('s2','if «BODY» then','scope_withheld'),('s3','BODY','unknown_scope'),('s4','perhaps [BODY]','scope_withheld'),('s5','confirmed: BODY.','asserted_candidate_only')]:
            o,p=witnessed(self.bind,sid,wrap);ids,stock=self.make(o);x=self.ingress.plan(o,p,ids,stock,variant='typed_literal_scope_atom',mode='preserve');self.assertEqual(x.raw_scope_status,'unknown');self.assertFalse(x.authority or x.execution_permitted)
            self.assertTrue(all(k.scope_status==want for k in x.literal_spans if k.kind!='scope_delimiter'))
            self.assertTrue(all(k.scope_status=='lexical_scope_marker' for k in x.literal_spans if k.kind=='scope_delimiter'))
            self.assertEqual(x.protected_sites,tuple(sorted({i for k in x.literal_spans for i in k.token_ordinals})))
    def test_opaque_literal_atom_not_global_scope_bypass(self):
        # Stock grammar rejects literal tag brackets; atom-aware proposal is separate.
        o,p=witnessed(self.bind,'s0','confirmed: BODY.');ids,stock=self.make(o)
        stockscope=self.ingress.plan(o,p,ids,stock,variant='typed_literal_scope',mode='preserve');atom=self.ingress.plan(o,p,ids,stock,variant='typed_literal_scope_atom',mode='preserve')
        self.assertEqual(stockscope.scope_status,'unknown');self.assertEqual(atom.raw_scope_status,'unknown');self.assertEqual(atom.scope_status,'candidate');self.assertEqual(atom.actual_ids,stockscope.actual_ids);self.assertIsNotNone(atom.scope_masked_sha);self.assertEqual(o.raw[slice(*atom.opaque_atom)],'entity[id1] name[Ána]'.encode())
        o,p=witnessed(self.bind,'s1','confirmed: BODY. ]');ids,stock=self.make(o);x=self.ingress.plan(o,p,ids,stock,variant='typed_literal_scope_atom',mode='preserve');self.assertEqual(x.scope_status,'unknown');self.assertTrue(all(k.scope_status=='unknown_scope'for k in x.literal_spans))
        o,p=witnessed(self.bind,'s2','if «BODY» then');ids,stock=self.make(o);x=self.ingress.plan(o,p,ids,stock,variant='typed_literal_scope_atom',mode='preserve');self.assertTrue(all(k.scope_status=='scope_withheld'for k in x.literal_spans if k.kind!='scope_delimiter'))
    def test_cross_boundary_marker_refuses(self):
        from span_scope import ScopeAtlas,ScopeRow
        pre=b'prefix entity[';post=b'.';rs=[]
        for i in range(4):
            raw=pre+f'value{i}'.encode()+post;rs.append(ScopeRow(str(i),str(i),'fit'if i<2 else 'cal',raw,0,len(pre),len(raw)-1,len(raw),'asserted'))
        ingress=TypedIngress(self.bind,ScopeAtlas(rs),self.bpe);o,p=witnessed(self.bind,'s','prefix BODY.');ids,stock=self.make(o);x=ingress.plan(o,p,ids,stock,variant='typed_literal_scope_atom');self.assertEqual(x.scope_status,'unknown_crossing_marker');self.assertTrue(all(k.scope_status=='unknown_scope'for k in x.literal_spans));self.assertFalse(x.authority)
    def test_stale_forgery_wrong_bpe_no_plan(self):
        o,p=witnessed(self.bind,'s1','confirmed: BODY.');ids,stock=self.make(o);x=self.ingress.plan(o,p,ids,stock,mode='preserve')
        for altered in (ids[:-1],ids+(ids[-1],)):
            with self.assertRaises(ValueError):self.ingress.plan(o,p,altered,stock)
        with self.assertRaises(ValueError):self.ingress.plan(o,dataclasses.replace(p),ids,stock)
        forged=dataclasses.replace(x,authority=True);self.assertFalse(self.ingress.current(forged,o,p,ids,stock));self.bind.revoke('s1',p);self.assertFalse(self.ingress.current(x,o,p,ids,stock))
    def test_owner_homonym_and_stock_id_type(self):
        a,p=witnessed(self.bind,'s1','confirmed: BODY.');b,q=witnessed(self.bind,'s2','confirmed: BODY.',bare='entity[id2] name[Ána] giver 12 kg warning archive route');x=self.ingress.plan(a,p,*self.make(a));y=self.ingress.plan(b,q,*self.make(b));self.assertNotEqual(x.identity_digest,y.identity_digest);self.assertEqual(a.identity.text(a.raw),b.identity.text(b.raw))
        ids,stock=self.make(a)
        with self.assertRaises(ValueError):self.ingress.plan(a,p,ids,(True,))
        out=[]
        def t():out.append(self.ingress.current(x,a,p,ids,stock))
        th=threading.Thread(target=t);th.start();th.join();self.assertEqual(out,[False])
        async def f():return self.ingress.current(x,a,p,ids,stock)
        self.assertFalse(asyncio.run(f()));self.assertTrue(self.ingress.current(x,a,p,ids,stock))
    def test_nonmatched_dose_stock_fallback(self):
        o,p=witnessed(self.bind,'s1','confirmed: BODY.');ids=self.bpe.encode(o.raw);z=self.ingress.plan(o,p,ids,ids,mode='preserve');self.assertEqual(z.chosen_ids,ids);self.assertEqual(z.added_sites,());self.assertNotEqual(z.dose_status,'qualified')
    def test_scope_and_claim_not_identity(self):
        a,p=witnessed(self.bind,'s1','confirmed: BODY.');b,q=witnessed(self.bind,'s2','not that BODY;');x=self.ingress.plan(a,p,*self.make(a));y=self.ingress.plan(b,q,*self.make(b));self.assertEqual(x.identity_digest,y.identity_digest);self.assertNotEqual(x.source_sha,y.source_sha);self.assertFalse(self.ingress.current(x,b,q,*self.make(b)));self.ingress.close();self.assertFalse(self.ingress.current(x,a,p,*self.make(a)))
if __name__=='__main__':unittest.main()

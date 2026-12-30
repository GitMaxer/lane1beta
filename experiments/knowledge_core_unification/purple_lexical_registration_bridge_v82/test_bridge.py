"""Focused actual disposable Bank/stale scope seam tests; no physical organism."""
import os,unittest,dataclasses
from pathlib import Path
import torch
from sidecar import Codec,Sidecar
from bridge import Bridge
from registration import Session,Tokenizer
from pilot_scope import Registry
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from run import literal,init_bank,native_exact


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);a=Path(os.environ['P82_GPT2_ASSETS']);cls.codec=Codec(a/'vocab.json',a/'merges.txt')
        _init_bpe_worker(str(a/'vocab.json'),str(a/'merges.txt'));cls.tok=Tokenizer(*_worker_bpe_state())
        cls.enc=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=71)
    def session(self,*receipts):
        reg=Registry()
        for r in receipts:reg.add(r)
        owner=init_bank();s=Session(owner,reg,self.tok,self.enc)
        return owner,s,Bridge(s)
    def side(self,r,mode='flat_prefix',scope=None,ids=None):
        text=r.raw.decode()
        if ids is None:ids=Flat.encode_text(None,text)if mode!='exact'else native_exact(text)
        return Sidecar(self.codec,ids,None if mode=='presented_only'else r.raw,mode,scope or r.scope)
    def assertRefused(self,fn,s):
        before=s.snapshot()
        with self.assertRaises((ValueError,UnicodeError)):fn()
        self.assertEqual(before,s.snapshot())
    def test_exact_whitespace_support_not_literal_token_export(self):
        r=literal('one','The young architect follows the old engineer.','young architect');owner,s,b=self.session(r);z=self.side(r);ticket=z.ticket_fixture()
        p=b.prepare(owner,r,z,ticket);stock=s.packet(r)
        self.assertEqual(p.packet,stock);self.assertEqual(p.support_left,b' ');self.assertIsNone(p.exact_literal_token_slice)
        self.assertEqual(z.piece_bytes(p.token_slices),b'young architect')
        self.assertTrue(torch.equal(s.anchor(p.packet),s.anchor(stock)))
        self.assertRefused(lambda:z.by_range(*p.interval,'token',ticket),s)
    def test_split_grapheme_and_symbol_have_no_admission(self):
        for name,text,span in [('gr','cafe\u0301 follows Mira','cafe'),('sy','agent=👩🏽\u200d💻','👩🏽\u200d💻')]:
            r=literal(name,text,span);owner,s,b=self.session(r);z=self.side(r)
            self.tok.prove(r,z.ids) # exact P58 byte token proof alone accepts
            self.assertRefused(lambda:b.prepare(owner,r,z,z.ticket_fixture()),s)
    def test_raw_transform_no_original_and_alternate_ids(self):
        for name,text,mode in [('trim','  Mira  ','flat_prefix'),('exact','Mira','exact'),('missing','Mira','presented_only')]:
            r=literal(name,text,'Mira');owner,s,b=self.session(r);z=self.side(r,mode)
            self.assertRefused(lambda:b.prepare(owner,r,z,z.ticket_fixture()),s)
        r=literal('alternate','Mira','Mira');owner,s,b=self.session(r);v={x:i for i,x in enumerate(self.codec._bytes)if len(x)==1}
        z=self.side(r,ids=[v[bytes([x])]for x in b' Mira']);self.assertRefused(lambda:b.prepare(owner,r,z,z.ticket_fixture()),s)
    def test_complete_lexeme_may_still_overlap_unrelated_punctuation(self):
        r=literal('possessive',"John's book",'s');owner,s,b=self.session(r);z=self.side(r);ticket=z.ticket_fixture()
        v=z.by_range(r.start+1,r.end+1,'lexeme',ticket)
        self.assertEqual(v.raw,b's')
        self.assertIsNone(v.token_ids)
        self.assertRefused(lambda:b.prepare(owner,r,z,ticket),s)
        with self.assertRaises(ValueError):self.tok.prove(r,z.ids)
    def test_same_scope_repeated_is_not_independent_authority(self):
        r=literal('left','Mira Mira','Mira',0,'same','source');other=literal('right','Mira Mira','Mira',1,'same','source')
        owner,s,b=self.session(r,other);z=self.side(r);self.assertTrue(s.registry.current(r));self.assertTrue(s.registry.current(other))
        self.assertRefused(lambda:b.prepare(owner,r,z,z.ticket_fixture()),s)
    def test_scope_and_selected_support_tamper_no_write(self):
        r=literal('one','The young architect follows the old engineer.','young architect');owner,s,b=self.session(r);z=self.side(r);t=z.ticket_fixture();p=b.prepare(owner,r,z,t)
        self.assertRefused(lambda:b.begin(owner,dataclasses.replace(p,selected_sites=p.selected_sites[::-1]),z,t),s)
        self.assertRefused(lambda:b.begin(owner,dataclasses.replace(p,source_stream_sha='0'*64),z,t),s)
        self.assertRefused(lambda:b.begin(owner,p,z,dataclasses.replace(t,scope='foreign')),s)
        self.assertRefused(lambda:b.begin(init_bank(),p,z,t),s)
        self.assertIsNone(b.registrar._pending)
    def test_pending_authorize_cancel_and_injected_rollback(self):
        r=literal('one','Mira follows Oleg','Mira');owner,s,b=self.session(r);z=self.side(r);t=z.ticket_fixture();p=b.prepare(owner,r,z,t)
        before=s.snapshot();stage=b.begin(owner,p,z,t);self.assertEqual(before,s.snapshot())
        self.assertRefused(lambda:b.commit(owner,stage,z,t),s)
        b.cancel(owner,stage,z,t);self.assertEqual(before,s.snapshot())
        stage=b.begin(owner,p,z,t);self.assertRefused(lambda:b.commit(owner,stage,z,t,authorize=True,inject_failure=True),s)
        self.assertIsNone(b._binding);self.assertIsNone(b.registrar._pending)
        stage=b.begin(owner,p,z,t);e=b.commit(owner,stage,z,t,authorize=True);self.assertEqual(e.row,0)
        self.assertEqual(s.scoped_read(owner,p.packet)[0],0)
    def test_revocation_after_pending_prevents_commit(self):
        r=literal('one','Mira follows Oleg','Mira');owner,s,b=self.session(r);z=self.side(r);t=z.ticket_fixture();p=b.prepare(owner,r,z,t);stage=b.begin(owner,p,z,t)
        digest=owner.digest();s.registry.revoke(r.occurrence_id);self.assertEqual(digest,owner.digest())
        self.assertRefused(lambda:b.commit(owner,stage,z,t,authorize=True),s);b.discard_stale();self.assertEqual(digest,owner.digest())
    def test_distinct_event_scopes_repeat_support_not_merged(self):
        r=literal('left','Mira Mira','Mira',0);r2=literal('right','Mira Mira','Mira',1);owner,s,b=self.session(r,r2)
        snapshots=[]
        for item in (r,r2):
            z=self.side(item);t=z.ticket_fixture();p=b.prepare(owner,item,z,t);stage=b.begin(owner,p,z,t);e=b.commit(owner,stage,z,t,authorize=True)
            snapshots.append((p,e))
        p,e=snapshots[0];q,f=snapshots[1];self.assertEqual(p.packet.selected_ids,q.packet.selected_ids);self.assertNotEqual(p.selected_sites,q.selected_sites)
        self.assertEqual(e.vector_sha,f.vector_sha);self.assertNotEqual(e.row,f.row)

if __name__=='__main__':unittest.main()

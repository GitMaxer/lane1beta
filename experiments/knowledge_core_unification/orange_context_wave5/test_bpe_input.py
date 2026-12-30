import os,unittest,tempfile
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

from compiler import grounding,dataset,observed,Ground
from bpe_input import BPECodec,BPEInputAuthority
from bpe_benchmark import source_core,install_fact,fixture_request
from address import AddressAuthority
from bank import ContextBank
from test_context import owner,Q
from writer import ReadoutBanks

class BPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec=BPECodec(Path(os.environ["ORANGE_BPE_ASSETS"]))
        cls.g=grounding();cls.train,_=dataset()

    def setUp(self):
        self.binder=BPEInputAuthority(self.codec,self.g,self.train);self.k=source_core(7217)
        self.a=AddressAuthority(self.k,input_binding=self.binder);self.o=owner(7217);self.bank=ContextBank(self.o,self.a,capacity=32)
        self.label=dict(roles={"giver":"h0","receiver":"h1"},context="k0",requested_role="giver")
        install_fact(self.k,("h0","h1","k0"))
        self.x=observed("a","group-a",0,0,"h0","h1","k0","giver",aliases=(0,0,0,0,0))
        self.y=observed("b","group-b",1,1,"h0","h1","k0","giver",aliases=(1,1,1,1,1))
        self.r=fixture_request(self.k,self.x,self.label);self.s=fixture_request(self.k,self.y,self.label)

    def test_exact_bpe_aliases_same_address_native_singleton(self):
        r=self.binder.bind(self.r);s=self.binder.bind(self.s)
        self.assertEqual((r.status,s.status),("bound","bound"))
        self.assertNotEqual(r.ids,s.ids)
        self.assertEqual(self.a.qualify(self.r).address,self.a.qualify(self.s).address)
        self.assertTrue(any(x.split_utf8 for x in s.spans))
        stage=self.bank.prepare(self.o,self.r,Q);self.assertEqual(stage.row,0)
        self.bank.commit(self.o,stage)
        before=self.bank.snapshot(self.o)[1];ref=before.clone([0])
        ReadoutBanks._imprint_ca3_pole(ref,torch.from_numpy(Q.copy()),list(s.ids),[],1.)
        self.assertEqual(self.bank.read(self.o,self.s,Q).row,0)
        merge=self.bank.prepare(self.o,self.s,Q);self.assertEqual((merge.status,merge.row),("MERGE",0))
        self.bank.commit(self.o,merge)
        self.assertEqual(ref.digest(),self.bank.snapshot(self.o)[1].digest())

    def test_wrong_role_wrong_span_wrong_cue_refused(self):
        self.assertEqual(self.a.qualify(replace(self.r,focus="receiver")).status,"chart_role_or_source_mismatch")
        changed=replace(self.r.spans[0],start=self.r.spans[0].start+1)
        self.assertNotEqual(self.a.qualify(replace(self.r,spans=(changed,)+self.r.spans[1:])).status,"observed")
        fake=replace(self.r.spans[0],cue=replace(self.r.spans[0].cue,identity="h2"))
        self.assertNotEqual(self.a.qualify(replace(self.r,spans=(fake,)+self.r.spans[1:])).status,"observed")
        # A compiler candidate has no source authority without current UKC cues.
        other=source_core(13);install_fact(other,("h0","h1","k0"))
        x=AddressAuthority(other,input_binding=self.binder)
        self.assertEqual(x.qualify(self.r).status,"unqualified_input_cue")

    def test_revoked_grounding_cannot_repin_existing_pole(self):
        stage=self.bank.prepare(self.o,self.r,Q);self.bank.commit(self.o,stage)
        proposed=self.bank.prepare(self.o,self.s,Q)
        literal=self.x.slots[0].literal
        # exact old alias evidence: first identity literal, two declared groups
        old=next(g for g in self.g if g.kind=="identity" and g.literal=="Zél".encode())
        self.binder.revoke(old.sid)
        with self.assertRaises(ValueError):self.bank.commit(self.o,proposed)
        self.assertNotEqual(self.a.qualify(self.r).status,"observed")
        self.assertEqual(self.a.qualify(self.s).status,"observed")
        self.assertEqual(self.bank.read(self.o,self.s,Q).status,"no_current_pole")
        with self.assertRaises(ValueError):self.binder.append(old)
        new=self.bank.prepare(self.o,self.s,Q)
        self.assertEqual((new.status,new.row),("APPEND",1))
        self.bank.commit(self.o,new)

    def test_conflicting_new_grounding_revokes_authority_without_mutating_fact(self):
        stage=self.bank.prepare(self.o,self.r,Q);self.bank.commit(self.o,stage)
        before=self.bank.snapshot(self.o)[1].digest()
        self.binder.append(Ground("observed-conflict","other-group","identity","Zél".encode(),"h2"))
        self.assertNotEqual(self.a.qualify(self.r).status,"observed")
        self.assertEqual(self.bank.read(self.o,self.r,Q).row,None)
        self.assertEqual(self.bank.snapshot(self.o)[1].digest(),before)
        self.assertEqual(self.a.qualify(self.s).status,"observed")

    def test_explicit_cue_revocation_stale_stage_and_new_wrapper_no_repin(self):
        p=self.bank.prepare(self.o,self.r,Q);self.bank.commit(self.o,p)
        pending=self.bank.prepare(self.o,self.s,Q);before=self.bank.snapshot(self.o)[1].digest()
        self.binder.revoke_cue(self.r.scope,self.r.query_id,self.r.spans[0].cue.witnesses[0][0])
        with self.assertRaises(ValueError):self.bank.commit(self.o,pending)
        self.assertEqual(self.a.qualify(self.r).status,"chart_revoked_cue")
        self.assertEqual(self.bank.read(self.o,self.s,Q).status,"no_current_pole")
        self.assertEqual(before,self.bank.snapshot(self.o)[1].digest())

    def test_bpe_non_span_byte_and_asset_failure(self):
        with self.assertRaises(ValueError):self.codec.receipt(b"Hello",[dict(role="giver",anchor="x",literal="ello",start=1,end=5)])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"vocab.json").write_text("{}");(root/"merges.txt").write_text("")
            with self.assertRaises(ValueError):BPECodec(root)
        with self.assertRaises(ValueError):self.codec.tokens(b" leading")
        with self.assertRaises(UnicodeError):self.codec.tokens(b"\xff")

    def test_source_fact_revocation_independent_from_chart(self):
        p=self.bank.prepare(self.o,self.r,Q);self.bank.commit(self.o,p)
        from knowledge_core import Evidence
        self.k.observe(Evidence("world","r","scene:h0:h1:k0","w0","source-0",0,"retract"))
        self.assertEqual(self.binder.bind(self.r).status,"bound")
        self.assertEqual(self.a.qualify(self.r).status,"insufficient_evidence")
        self.assertEqual(self.bank.read(self.o,self.s,Q).row,None)

if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()

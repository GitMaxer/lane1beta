"""Focused exact nested source packet mechanics; actual CPU codec/role components."""
import os,unittest,dataclasses
from pathlib import Path
from sidecar import Codec,Sidecar
from lifecycle import RoleFrame,Kernel
from composite import *
from run import p63_runner,split,envelope,sites
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.core.sdr import CompositionalVSABPEEncoder

class CompositeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch;torch.set_num_threads(1)
        a=Path(os.environ['P88_GPT2_ASSETS']);cls.codec=Codec(a/'vocab.json',a/'merges.txt')
        _init_bpe_worker(str(a/'vocab.json'),str(a/'merges.txt'));cls.enc=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=71)
        cls.p63=p63_runner();cls.k={'canonical_dense':DenseKernelPin(),'compact_packed':Kernel()}
    def source(self,text='The doctor follows the pilot.',scope='owner'):
        ids=Flat.encode_text(None,text);return Sidecar(self.codec,ids,text.encode(),'flat_prefix',scope),self.p63.parse(ids,0)
    def frame(self,mode,text='The doctor follows the pilot.',scope='owner'):
        side,f=self.source(text,scope);role=RoleFrame(self.enc,self.k[mode],'delta'if mode=='canonical_dense'else 'packed',scope,list(side.ids),f)
        return side,role
    def test_roundtrip_exact_canonical_and_packed(self):
        a=[]
        for mode in MODES:
            side,role=self.frame(mode);p,t,_,_=build(side,role,mode);s,r=restore(self.codec,self.enc,self.k[mode],p,t)
            self.assertEqual(side.packet(),s.packet());self.assertEqual(role.snapshot(),r.snapshot());a.append((s.packet(),r.bundle()))
        self.assertEqual(a[0][0],a[1][0]);self.assertEqual(a[0][1].numpy().tobytes(),a[1][1].numpy().tobytes())
    def test_valid_nested_packets_wrong_ordered_source_refuse(self):
        for mode in MODES:
            side,r=self.frame(mode);p,t,_,_=build(side,r,mode)
            alt,f=self.source('The doctor follows the guard.');a,b=split(p)
            new=alt.packet()if mode=='canonical_dense'else compact.pack(alt)
            f=envelope(mode,new,b);ft=dataclasses.replace(t,source=alt.ticket_fixture(),envelope_pin=f[-32:].hex())
            with self.assertRaises(ValueError):restore(self.codec,self.enc,self.k[mode],f,ft)
            self.assertEqual(r.snapshot(),b)
    def test_source_scope_and_same_byte_alternate_tokenization_refuse(self):
        side,r=self.frame('compact_packed');p,t,_,_=build(side,r,'compact_packed')
        other=Sidecar(self.codec,side.ids,side.original,side.mode,'other')
        with self.assertRaises(ValueError):build(other,r,'compact_packed')
        v={x:i for i,x in enumerate(self.codec._bytes)if len(x)==1};ids=[v[bytes([x])]for x in side.presented]
        other=Sidecar(self.codec,ids,side.original,side.mode,side.scope)
        self.assertEqual(other.presented,side.presented);self.assertNotEqual(other.token_stream_sha,side.token_stream_sha)
        with self.assertRaises(ValueError):build(other,r,'compact_packed')
        self.assertEqual(build(side,r,'compact_packed')[0],p)
    def test_outer_digest_extent_format_and_stale_nested_epoch(self):
        side,r=self.frame('compact_packed');p,t,_,_=build(side,r,'compact_packed')
        for data,receipt in [(p[:-1],t),(p,dataclasses.replace(t,envelope_pin='0'*64)),(p,dataclasses.replace(t,mode='canonical_dense')),
                             (p,dataclasses.replace(t,role=dataclasses.replace(t.role,epoch=1)))]:
            with self.assertRaises(ValueError):restore(self.codec,self.enc,self.k['compact_packed'],data,receipt)
    def test_declared_phrase_support_not_literal_token_claim(self):
        side,f=self.source();ag,rec=sites(list(side.ids),0)
        self.assertFalse(phrase_support(side,f['AGENT'],ag));self.assertFalse(phrase_support(side,f['RECIPIENT'],rec))
        with self.assertRaises(ValueError):phrase_support(side,f['AGENT'],rec)
    def test_format_mismatch_refused_without_change(self):
        side,r=self.frame('canonical_dense');p,t,_,_=build(side,r,'canonical_dense')
        with self.assertRaises(ValueError):build(side,r,'compact_packed')
        self.assertEqual(build(side,r,'canonical_dense')[0],p)

if __name__=='__main__':unittest.main()

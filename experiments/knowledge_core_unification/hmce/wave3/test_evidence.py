"""Actual BPE evidence contract; no native learning or model fit in this test."""
import importlib.util,sys,unittest
from dataclasses import replace
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3];sys.path[:0]=[str(ROOT),str(HERE.parent),str(HERE.parent/"wave2")]
from evidence import Compiler,byte_events
from multimodal import Packet,View,TypingCore
def codec():
    p=HERE.parents[1]/"input_compiler"/"compiler.py"
    spec=importlib.util.spec_from_file_location("verified_input",p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m.BPE(ROOT/"ziwago/app/tokenizer.py",ROOT/"data/gpt2/vocab.json",ROOT/"data/gpt2/merges.txt")
class NativeByteAdapter:
    # Only the actual independent BPE adapter is used, not a mock Flat.
    def __init__(self):
        self.b=codec();self._id_to_token_raw=self.b.inv
    def encode_text(self,text):return list(self.b.encode(text.encode()))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.byte=NativeByteAdapter()
    def test_exact_unicode_bpe(self):
        raw="Нора passed a parcel to Sam. Who gave it?"
        ids=self.byte.encode_text(raw);ev=byte_events(self.byte,raw,ids)
        self.assertEqual(ev[0][1],-1);self.assertEqual(ev[-1][2],len(raw.encode()))
        with self.assertRaises(ValueError):byte_events(self.byte,raw,ids[:-1])
    def test_source_packet_binding_and_unknown(self):
        raw="The lamp glows."
        p=Packet("scene","occ",(View("text",(raw,)),))
        packets={raw:p};m=TypingCore()
        c=Compiler(m,self.byte,packets);r=c.compile(raw)
        self.assertEqual(r[0].scores,(0.,)*7)
        self.assertIsNone(c.compile("unregistered"))
        self.assertIsNone(c.compile(raw,replace(c.sources[raw])))
        packets[raw]=replace(p,views=(View("text",("different",)),))
        self.assertIsNone(c.compile(raw))
    def test_nonassertive_source_abstains(self):
        raw="Perhaps the lamp glows."
        c=Compiler(TypingCore(),self.byte,{raw:Packet("s","o",(View("text",(raw,)),))})
        self.assertIsNone(c.compile(raw))
if __name__=="__main__":unittest.main(verbosity=2)

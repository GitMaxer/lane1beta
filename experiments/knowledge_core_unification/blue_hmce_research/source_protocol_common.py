"""Offline source-only exact BPE/byte occurrence receipts, no Flat owner."""
from __future__ import annotations
import base64,hashlib,importlib.util,json
from pathlib import Path
VOCAB_SHA='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
MERGES_SHA='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'
REPO=Path(__file__).resolve().parents[3]
def sha(b):return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
class OfflineBPE:
    def __init__(self,vocab,merges):
        v=Path(vocab);m=Path(merges);require(sha(v.read_bytes())==VOCAB_SHA and sha(m.read_bytes())==MERGES_SHA,'exact pinned public GPT2 assets')
        p=REPO/'ziwago/app/tokenizer.py';spec=importlib.util.spec_from_file_location('offline_protocol_tokenizer',p);tok=importlib.util.module_from_spec(spec);spec.loader.exec_module(tok);tok._init_bpe_worker(str(v),str(m));self.tok=tok;self.vocab=tok._WORKER_VOCAB;self.merges=tok._WORKER_MERGES;self.cache={};reverse={i:t for t,i in self.vocab.items()};self.bytes={i:bytes(tok._GPT2_BYTE_DECODER[c]for c in t)for i,t in reverse.items()};self.pins=dict(vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,tokenizer_sha=sha(p.read_bytes()))
    def encode(self,raw):
        require(type(raw)is bytes and raw==raw.strip(),'exact source bytes no leading/trailing whitespace');source=raw.decode('utf-8','strict')
        ids=[t for piece in self.tok._GPT2_PAT.findall(' '+source)for t in self.tok._bpe_encode_piece(piece,self.vocab,self.merges,self.cache)];pieces=[self.bytes[t]for t in ids];require(b''.join(pieces)==b' '+raw,'expected pinned BPE exact source bytes')
        off=0;bounds=[]
        for p in pieces:bounds.append((off,off+len(p)));off+=len(p)
        return dict(ids=ids,pieces_b64=[base64.b64encode(p).decode()for p in pieces],bounds=bounds,ids_sha=sha(canonical(ids).encode()))
    def span(self,raw,bpe,a,b):
        require(0<=a<b<=len(raw),'valid source byte span');sites=[i for i,(l,r)in enumerate(bpe['bounds'])if l<b+1 and r>a+1];require(sites,'nonempty occurrence witness')
        return dict(start=a,end=b,literal=raw[a:b].decode(),sites=sites,ids=[bpe['ids'][i]for i in sites])

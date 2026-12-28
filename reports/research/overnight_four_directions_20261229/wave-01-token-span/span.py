"""Detached strict byte receipts and coarse grapheme-aware sensory span view."""
import hashlib
import regex
import unicodedata
import torch
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER,_GPT2_BYTE_ENCODER,_GPT2_PAT,_bpe_encode_piece,_worker_bpe_state

def raw_bytes(raw_vocab,ids):
    result=bytearray()
    for i in ids:
        if type(i) is not int or i not in raw_vocab or i==50256:
            raise ValueError('invalid or special BPE ID for sensory text')
        try:result.extend(_GPT2_BYTE_DECODER[c] for c in raw_vocab[i])
        except KeyError as e:raise ValueError('invalid GPT2 byte alphabet') from e
    return bytes(result)
def recover(raw_vocab,ids):
    b=raw_bytes(raw_vocab,ids)
    if not b:raise ValueError('empty source')
    return b,b.decode('utf-8','strict')
def byte_ids(b):
    vocab,_,_=_worker_bpe_state()
    return tuple(int(vocab[_GPT2_BYTE_ENCODER[v]]) for v in b)
def encode_exact(s):
    vocab,merges,cache=_worker_bpe_state()
    pieces=_GPT2_PAT.findall(s)
    if ''.join(pieces)!=s:raise ValueError('native pretokenizer did not cover source')
    return tuple(t for piece in pieces for t in _bpe_encode_piece(piece,vocab,merges,cache))
def classify(g):
    if g.isspace():return 'space'
    if any(unicodedata.category(c)[0] in ('L','N','M') for c in g):return 'lexical'
    return 'symbol'
def spans(s):
    out=[]
    for g in regex.findall(r'\X',s):
        kind=classify(g)
        # Keep punctuation/emoji clusters separate, preserve lexical runs.
        if out and kind!='symbol' and out[-1][0]==kind: out[-1]=(kind,out[-1][1]+g)
        else:out.append((kind,g))
    assert ''.join(x[1] for x in out)==s
    return out
def unit(x):
    norm=float(x.norm())
    if not torch.isfinite(x).all() or norm<=1e-8:raise ValueError('invalid native sensory vector')
    return x/norm
@torch.no_grad()
def span_view(core,ids):
    b,s=recover(core._id_to_token_raw,ids)
    records=[];vectors=[];weights=[]
    offset=0
    for kind,text in spans(s):
        sid=encode_exact(text)
        assert raw_bytes(core._id_to_token_raw,sid)==text.encode('utf-8')
        q=unit(torch.stack([unit(core.get_vec64(i)) for i in sid]).mean(0))
        w=.25 if kind=='space' else 1.
        length=len(text.encode('utf-8'))
        records.append(dict(kind=kind,text=text,start=offset,end=offset+length,ids=sid,len_graphemes=len(regex.findall(r'\X',text)),weight=w))
        offset+=length;vectors.append(q*w);weights.append(w)
    assert offset==len(b)
    result=unit(core._transmit_temporal_vector(unit(torch.stack(vectors).sum(0))))
    return result,dict(bytes_sha=hashlib.sha256(b).hexdigest(),byte_length=len(b),spans=records,total_weight=sum(weights),exact_ids=encode_exact(s))

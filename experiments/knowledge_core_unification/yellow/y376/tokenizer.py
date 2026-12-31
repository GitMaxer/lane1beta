"""Pure local-cache use of native tokenizer primitives, no host mutation."""
from ziwago.app.tokenizer import _GPT2_PAT,_bpe_encode_piece,_worker_bpe_state
def encode(text):
    if not isinstance(text,str):raise ValueError('text')
    text=text.strip()
    if not text:return []
    vocab,merges,_=_worker_bpe_state()
    private={};ids=[]
    for p in _GPT2_PAT.findall(" "+text):
        ids.extend(_bpe_encode_piece(p,vocab,merges,private))
    return ids

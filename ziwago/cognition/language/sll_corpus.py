"""Document-safe memmap streams of the fixed native GPT2 token IDs for SLL training."""
from __future__ import annotations
import hashlib,json,sqlite3,unicodedata
from pathlib import Path
import numpy as np
import torch

VOCAB_SIZE=50257
EOS_ID=50256


def document_key(text):
    return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',text).split()).encode()).digest()


def prepare_sll_documents(out,train_docs,heldout_docs,codec,*,train_budget,heldout_budget):
    """Reserve heldout docs before training; use disk-backed exact dedup.

    Offsets retain each document boundary. Whole documents are accepted only
    within the token budget; no artificial document crossing during training.
    """
    if codec.vocab_size!=VOCAB_SIZE or codec.eos_token_id!=EOS_ID:
        raise ValueError('SLL corpus must use native 50257-token GPT2 vocabulary')
    if min(train_budget,heldout_budget)<2:raise ValueError('Invalid token budgets')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    conn=sqlite3.connect(out/'dedup.sqlite');conn.execute('CREATE TABLE seen (sha BLOB PRIMARY KEY) WITHOUT ROWID')
    def write(split,docs,budget):
        tokens=documents=duplicates=oversize=0;th=hashlib.sha256();oh=hashlib.sha256()
        tp=out/f'{split}.u16';op=out/f'{split}.offsets.u64';origin=bytes(8)
        with tp.open('xb') as tf,op.open('xb') as of:
            of.write(origin);oh.update(origin)
            for text in docs:
                if not isinstance(text,str):raise ValueError('Corpus document is not a string')
                text=text.strip()
                if not text:continue
                key=document_key(text)
                if conn.execute('SELECT 1 FROM seen WHERE sha=?',(key,)).fetchone():duplicates+=1;continue
                ids=codec.encode(text)
                if not ids:continue
                if any(type(x) is not int or not 0<=x<VOCAB_SIZE for x in ids):raise ValueError('Invalid native token ID')
                if tokens+len(ids)+1>budget:
                    oversize+=1
                    if tokens and budget-tokens<128:break
                    continue
                raw=np.asarray([*ids,EOS_ID],dtype='<u2').tobytes();tf.write(raw);th.update(raw)
                tokens+=len(ids)+1;documents+=1;offset=int(tokens).to_bytes(8,'little');of.write(offset);oh.update(offset)
                conn.execute('INSERT INTO seen VALUES (?)',(key,))
                if documents%1024==0:conn.commit()
                if budget-tokens<2:break
        conn.commit()
        if not documents:raise ValueError(f'No usable {split} documents')
        return {'tokens':tokens,'documents':documents,'token_file':tp.name,'offset_file':op.name,'token_sha256':th.hexdigest(),'offset_sha256':oh.hexdigest(),'duplicates_excluded':duplicates,'oversize_excluded':oversize}
    try:
        heldout=write('heldout',heldout_docs,heldout_budget);train=write('train',train_docs,train_budget)
    finally:conn.close()
    m={'format':'ziwago.sll-document-corpus.v1','vocab_size':VOCAB_SIZE,'eos_token_id':EOS_ID,'tokenizer_sha256':codec.sha256,
       'split_policy':'heldout reserved first; normalized exact document hashes disjoint, no semantic dedup', 'train':train,'heldout':heldout}
    (out/'manifest.json').write_text(json.dumps(m,indent=2));return m


class DocumentWindows:
    """Next-token windows that never cross a document; masked padding only."""
    def __init__(self,root,split,length,*,verify=True):
        root=Path(root);self.manifest=json.loads((root/'manifest.json').read_text());m=self.manifest
        if m.get('format')!='ziwago.sll-document-corpus.v1' or m['vocab_size']!=VOCAB_SIZE or m['eos_token_id']!=EOS_ID:raise ValueError('Not native GPT2 SLL corpus')
        if split not in ('train','heldout') or type(length) is not int or length<1:raise ValueError('Invalid split/window')
        r=m[split];self.length=length
        for key in ('token','offset'):
            path=root/r[f'{key}_file']
            if verify:
                with path.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=r[f'{key}_sha256']:raise ValueError('Corpus shard digest mismatch')
        self.tokens=np.memmap(root/r['token_file'],dtype='<u2',mode='r');self.offsets=np.memmap(root/r['offset_file'],dtype='<u8',mode='r')
        if len(self.offsets)!=r['documents']+1 or self.offsets[0]!=0 or self.offsets[-1]!=len(self.tokens) or len(self.tokens)!=r['tokens'] or np.any(self.offsets[1:]<=self.offsets[:-1]):raise ValueError('Invalid document boundaries')
        positions=np.diff(self.offsets)-1;self.cumulative=np.cumsum((positions+length-1)//length,dtype=np.uint64)
    def __len__(self):return int(self.cumulative[-1])
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        doc=int(np.searchsorted(self.cumulative,index,side='right'));prior=int(self.cumulative[doc-1]) if doc else 0
        start=int(self.offsets[doc])+(index-prior)*self.length;end=min(start+self.length+1,int(self.offsets[doc+1]));raw=torch.from_numpy(np.array(self.tokens[start:end],dtype=np.int64));n=len(raw)-1
        x=torch.full((self.length,),EOS_ID,dtype=torch.long);y=x.clone();mask=torch.zeros(self.length,dtype=torch.bool);x[:n]=raw[:-1];y[:n]=raw[1:];mask[:n]=True
        return x,y,mask


def iter_document_batches(dataset,batch_size,*,seed=42,epochs=1):
    """Deterministic O(batch) shuffled traversal, no materialized randperm.

    An affine permutation modulo N with coprime stride covers every window
    exactly once per epoch. It is not a uniform permutation over all N!
    orders. Use fixed seed and preserve source offsets for audit/restart.
    """
    import math,random
    if type(batch_size) is not int or batch_size<1 or type(epochs) is not int or epochs<1 or not len(dataset):raise ValueError('Invalid batch schedule')
    n=len(dataset)
    for epoch in range(epochs):
        rng=random.Random(seed+epoch);offset=rng.randrange(n);stride=1 if n==1 else rng.randrange(1,n)
        while math.gcd(stride,n)!=1:stride+=1
        for lo in range(0,n,batch_size):
            rows=[dataset[(offset+i*stride)%n] for i in range(lo,min(lo+batch_size,n))]
            yield tuple(torch.stack(v) for v in zip(*rows))


class ContextDocumentWindows(DocumentWindows):
    """Document-local causal replay prefix; loss only on original targets.

    Every original next-token position is scored once per epoch. A preceding
    prefix is re-encoded to warm the recurrent state, never imported from
    another document. This is finite-context BPTT, not uninterrupted life.
    """
    def __init__(self,root,split,length,*,context_tokens,verify=True):
        super().__init__(root,split,length,verify=verify)
        if type(context_tokens) is not int or context_tokens<1:
            raise ValueError("Positive context length required")
        self.context_tokens=context_tokens

    def __getitem__(self,index):
        if not 0<=index<len(self):
            raise IndexError(index)
        doc=int(np.searchsorted(self.cumulative,index,side="right"))
        prior=int(self.cumulative[doc-1]) if doc else 0
        start=int(self.offsets[doc])+(index-prior)*self.length
        end=min(start+self.length+1,int(self.offsets[doc+1]))
        left=max(int(self.offsets[doc]),start-self.context_tokens)
        raw=torch.from_numpy(np.array(self.tokens[left:end],dtype=np.int64))
        n=len(raw)-1;prefix=start-left
        total=self.length+self.context_tokens
        x=torch.full((total,),EOS_ID,dtype=torch.long);y=x.clone()
        valid=torch.zeros(total,dtype=torch.bool);loss=valid.clone()
        x[:n]=raw[:-1];y[:n]=raw[1:];valid[:n]=True;loss[prefix:n]=True
        return x,y,valid,loss

"""Experimental event-bound receipt registration using actual PilotScope/ReadLease.
Externally enrolled literal events are trusted fixture evidence; no fact truth or runtime lease.
"""
from dataclasses import dataclass
import hashlib,json
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease
from writer import Bank
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.app.tokenizer import _GPT2_PAT,_bpe_encode_piece,_GPT2_BYTE_DECODER

FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
def req(ok,msg):
    if not ok: raise ValueError(msg)
def hs(b):return hashlib.sha256(b).hexdigest()
def digest_json(x):return hs(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
def tsha(t):return hs(t.detach().cpu().contiguous().numpy().tobytes())

class Tokenizer:
    def __init__(self,vocab,merges,cache):
        self.vocab=vocab;self.merges=merges;self.cache=cache
        self.reverse={v:k for k,v in vocab.items()}
    def ids(self,raw):
        text=' '+raw.decode('utf-8','strict')
        return tuple(i for p in _GPT2_PAT.findall(text) for i in _bpe_encode_piece(p,self.vocab,self.merges,self.cache))
    def prove(self,receipt,full_ids):
        req(type(receipt) is LiteralOccurrence and type(full_ids) is tuple,'literal/ids type')
        req(all(type(t) is int and t in self.reverse for t in full_ids),'legal BPE')
        req(full_ids==self.ids(receipt.raw),'exact native tokenization')
        chunks=[bytes(_GPT2_BYTE_DECODER[c] for c in self.reverse[t]) for t in full_ids]
        raw=b''.join(chunks);req(raw==b' '+receipt.raw,'exact byte reconstruction')
        a,b=receipt.start+1,receipt.end+1;sites=[];pos=0;intervals=[]
        for i,z in enumerate(chunks):
            end=pos+len(z)
            if pos<b and end>a:
                sites.append(i);intervals.append((pos,end))
            pos=end
        req(bool(sites),'empty literal overlap')
        left,right=intervals[0][0],intervals[-1][1]
        req(left<=a<b<=right and all(c in b' \t\r\n' for c in raw[left:a]+raw[b:right]),'span crosses non-whitespace unrelated bytes')
        return tuple(sites),tuple(full_ids[i] for i in sites)

@dataclass(frozen=True)
class Packet:
    receipt:LiteralOccurrence
    full_ids:tuple
    sites:tuple
    selected_ids:tuple
    source_epoch:int
    @property
    def scope_key(self):return self.receipt.scope,self.receipt.occurrence_id
    @property
    def witness(self):
        r=self.receipt
        return digest_json([r.scope,r.source_id,r.revision,r.occurrence_id,r.raw_sha,r.start,r.end,r.role,r.source_class,r.identity,self.full_ids,self.sites,self.selected_ids])

@dataclass(frozen=True)
class Entry:
    packet:Packet
    row:int
    row_sha:str
    vector_sha:str

def row_sha(bank,row):return digest_json([tsha(getattr(bank,k)[row]) for k in FIELDS[:3]])

class Session:
    def __init__(self,owner,registry,tokenizer,encoder,capacity=32):
        req(type(owner) is Bank and owner.w_ca3_attractors.shape[0]==0,'fresh isolated native Bank component')
        self.owner=owner;self.registry=registry;self.tokenizer=tokenizer;self.encoder=encoder
        self.scope=PilotScope(owner,registry,capacity=capacity);self.rows=();self._entries={}
    def packet(self,receipt):
        full=self.tokenizer.ids(receipt.raw);sites,ids=self.tokenizer.prove(receipt,full)
        return Packet(receipt,full,sites,ids,self.registry.epoch)
    def snapshot(self):
        return (self.owner.digest(),tuple(sorted((k,e.row,e.row_sha,e.packet.witness,e.vector_sha) for k,e in self._entries.items())),
                tuple(r.receipt.occurrence_id for r in self.rows),self.registry.epoch)
    def anchor(self,packet):
        # Actual source-role encoder components; isolated controlled pool-to-cortex.
        # A commutative binary union makes the order and repetition collision explicit.
        sdr=torch.stack([self.encoder.encode_token_id(t) for t in packet.selected_ids]).amax(0)
        q=torch.nn.functional.normalize(self.encoder.w_proj@sdr,dim=0)
        req(q.shape==(64,) and bool(torch.isfinite(q).all()),'finite sensory anchor')
        return q
    def _validate(self,owner,p):
        self.scope.check(owner)
        req(type(p) is Packet and p.source_epoch==self.registry.epoch and self.registry.current(p.receipt),'current registry epoch and occurrence')
        sites,ids=self.tokenizer.prove(p.receipt,p.full_ids)
        req(p.sites==sites and p.selected_ids==ids,'ordered span occurrence exact sites/order/count')
        req(len(self.rows)==len(self._entries)==len(owner.w_ca3_attractors),'bank cardinality')
    def register(self,owner,copies,*,inject_failure=False):
        req(type(copies) is tuple and 0<len(copies)<=8,'bounded evidence multiplicity')
        p=copies[0]
        self._validate(owner,p)
        # Duplicate receipts are accepted only when every byte-level field agrees.
        # Separate event scopes are never coalesced by identical full source BPE.
        req(all(type(c) is Packet and c==p for c in copies),'conflicting evidence copies')
        before=self.snapshot();prior=self._entries.get(p.scope_key)
        if prior is not None:
            req(prior.packet.witness==p.witness and prior.row<len(self.rows) and row_sha(owner,prior.row)==prior.row_sha,'conflicting existing event or changed registered row')
            return 'REPEAT',prior
        # A lexical key can have many physical events. The fixture explicitly
        # enrolls independent event scopes; never manufacture one from geometry.
        req(not any(e.packet.receipt.scope==p.receipt.scope for e in self._entries.values()),'event scope already bound to another occurrence')
        q=self.anchor(p)
        actual_prior=capture_bank(owner)
        stage=self.scope.stage(owner,actual_prior,self.rows,p.receipt,q.numpy(),p.selected_ids,[],1.)
        req(stage is not None and stage.status=='APPEND' and stage.execution_permitted is False,'registration cannot merge or infer a new event row')
        self.scope.validate_stage(owner,capture_bank(owner),self.rows,stage)
        row=stage.row
        req(torch.equal(stage.bank.w_ca3_attractors[row],q),'native writer altered projected source anchor')
        e=Entry(p,row,row_sha(stage.bank,row),tsha(q))
        prior_fields={k:getattr(owner,k) for k in FIELDS}
        prior_rows=self.rows;prior_entries=self._entries
        try:
            for k in FIELDS:setattr(owner,k,getattr(stage.bank,k).detach().clone())
            if inject_failure:raise ValueError('injected failure after actual native staged writer')
            self.rows=stage.rows;self._entries={**self._entries,p.scope_key:e}
            req(self.registry.current(p.receipt) and self.registry.epoch==p.source_epoch and owner.digest()==stage.result_digest,'commit aftersource')
            for j in range(len(prior_rows)):
                req(row_sha(owner,j)==row_sha(actual_prior,j),'old physical row overwritten')
        except BaseException:
            for k,v in prior_fields.items():setattr(owner,k,v)
            self.rows=prior_rows;self._entries=prior_entries
            assert self.snapshot()==before
            raise
        return 'APPEND',e
    def scoped_read(self,owner,p,*,full_sdr=False):
        self._validate(owner,p)
        e=self._entries.get(p.scope_key)
        req(e is not None and e.packet.witness==p.witness and e.row<len(self.rows) and row_sha(owner,e.row)==e.row_sha,'exact current event-row binding')
        q=self.anchor(p);req(tsha(q)==e.vector_sha,'source encoder anchor drift')
        sdr=ReadoutMath.compute_cortical_sdr2048(list(p.full_ids if full_sdr else p.selected_ids))
        before=self.snapshot()
        with ReadLease(owner,self.scope,self.rows) as lease:
            d=lease.cleanup(owner,p.receipt.raw.decode(),p.receipt,q,sdr)
            req(d.receipt is not None and d.authority and not d.execution_permitted,'native scoped cleanup refusal')
            row,res,_=lease.resolve(owner,d.vector,d.receipt)
            req(row==e.row and torch.equal(d.vector,owner.w_ca3_attractors[e.row]),'scoped native row not exact')
        req(self.snapshot()==before,'native scoped read mutated registration')
        return (row,tsha(d.vector),float(d.receipt.score),float(res))

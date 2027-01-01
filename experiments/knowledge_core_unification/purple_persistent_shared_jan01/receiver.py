"""Independent Yellow proposal / Blue source-read verification and replay.
Trust concrete local body plus caller-supplied request, never transport text.
Receipt grants neither execution nor source authority.
"""
from collections import OrderedDict
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode,decode,require
from .interface import Adapter
from ..purple_integer_issued_query_jan01.query import Request
from .body import Body,valid_gate
MAX_FRAME=4<<20
def h(b):return sha256(b).hexdigest()
def state_pin(body):
    require(type(body)is Body and valid_gate(body.gate),'trusted concrete owner')
    return h(encode([body.state(),body.journal_pin()]))
@dataclass(frozen=True)
class Receipt:
    consumer:str
    status:str
    verified:bool
    replay:bool
    owner:str|None
    epoch:int|None
    generation:str|None
    source_directory:str|None
    request_sha:str|None
    frame_sha:str|None
    receipt_sha:str|None
    candidate:tuple|None=None
    evidence_status:str|None=None
    geometry_status:str|None=None
    execution_permitted:bool=field(default=False,init=False)
    source_authority:bool=field(default=False,init=False)
    proposal_authority:bool=field(default=False,init=False)
class Receiver:
    """Bounded replay history and monotonic source horizon per receiver.
    No data reconstruction or autonomous writer. Exact receipt remains
    idempotent even after bounded receipt history evicts old digests.
    """
    def __init__(self,consumer,namespace,budget=128):
        require(consumer in ('Yellow','Blue')and type(namespace)is str and 0<len(namespace)<=256 and type(budget)is int and 1<=budget<=1024,'typed receiver')
        self.consumer=consumer;self.namespace=namespace;self.budget=budget;self.floor=None;self.seen=OrderedDict()
    def refuse(self,status,s=None):
        s=s or {};return Receipt(self.consumer,status,False,False,s.get('owner'),s.get('epoch'),s.get('generation'),s.get('source_directory'),None,None,None)
    def receive(self,body,raw,request,*,expected_state):
        if type(body)is not Body or not valid_gate(body.gate):return self.refuse('foreign_body')
        try:s=body.state()
        except ValueError:return self.refuse('untrusted_source')
        if s['owner']!=self.namespace:return self.refuse('foreign_owner',s)
        if self.floor is not None:
            e,root,journal,atlas=self.floor
            if s['epoch']<e or s['epoch']==e and (s['source_directory']!=root or body.journal_pin()!=journal or s['atlas_root']!=atlas):return self.refuse('source_rollback_or_fork',s)
        if type(expected_state)is not str or expected_state!=state_pin(body):return self.refuse('stale_state_pin',s)
        if type(raw)is not bytes or not 0<len(raw)<=MAX_FRAME:return self.refuse('invalid_wire',s)
        try:
            actual=decode(raw,MAX_FRAME);require(type(actual)is dict and encode(actual)==raw,'canonical wire')
            # Independent all-source proof path, not producer certificate.
            independent=Adapter(body.gate,selective=False,work_cap=body.adapter.work_cap)
            if self.consumer=='Yellow':
                require(type(request)is Request,'typed proposal request')
                expected=independent.propose_batch((request,)).frames[0]
                if expected.status in ('interference','stale_or_pending'):return self.refuse('unverified_proposal',s)
                candidate=expected.selected if expected.status=='candidate_only'else None;ev=geo=None
            else:
                require(type(request)is bytes,'typed read request')
                expected=independent.read(request);candidate=None;ev=expected.factual.get('status');geo=expected.geometry.get('status')
                if geo=='interference':return self.refuse('unverified_read',s)
            require(expected.wire()==raw and not expected.execution_permitted,'wire/current proof mismatch')
            require(body.state()==s and state_pin(body)==expected_state,'source changed during receive')
            require(expected.owner==self.namespace and expected.epoch==s['epoch'] and expected.generation==s['generation']and expected.source_directory==s['source_directory'],'source pin mismatch')
            # Explicit monotone high-water mark prevents bringing a receiver
            # that already saw newer source back to an old checkpoint.
            digest=h(encode([self.consumer,self.namespace,expected_state,expected.request_sha,h(raw)]));is_replay=digest in self.seen
            self.floor=(s['epoch'],s['source_directory'],body.journal_pin(),s['atlas_root']);self.seen[digest]=None;self.seen.move_to_end(digest)
            while len(self.seen)>self.budget:self.seen.popitem(last=False)
            status='replay'if is_replay else ('candidate_only'if candidate is not None else 'read_verified'if self.consumer=='Blue'else 'abstention_verified')
            return Receipt(self.consumer,status,True,is_replay,expected.owner,expected.epoch,expected.generation,expected.source_directory,expected.request_sha,h(raw),digest,candidate,ev,geo)
        except (ValueError,TypeError,AttributeError,OverflowError):return self.refuse('wire_or_proof_mismatch',s)
    def checkpoint(self):
        return encode(dict(version='hkb.persistent-receiver-fence.v1',consumer=self.consumer,namespace=self.namespace,budget=self.budget,floor=self.floor,seen=tuple(self.seen)))
    @staticmethod
    def restore(blob,expected_sha,*,minimum_epoch=0):
        require(type(blob)is bytes and 0<len(blob)<=128<<10 and type(expected_sha)is str and h(blob)==expected_sha and type(minimum_epoch)is int and minimum_epoch>=0,'trusted receiver checkpoint')
        x=decode(blob,128<<10);require(type(x)is dict and set(x)=={'version','consumer','namespace','budget','floor','seen'}and encode(x)==blob and x['version']=='hkb.persistent-receiver-fence.v1','receiver checkpoint schema')
        cls=Yellow if x['consumer']=='Yellow'else Blue if x['consumer']=='Blue'else None;require(cls is not None,'receiver consumer')
        r=cls(x['namespace'],x['budget']);floor=x['floor']
        def sha(z):return type(z)is str and len(z)==64 and all(t in '0123456789abcdef'for t in z)
        require(floor is None and minimum_epoch==0 or type(floor)is list and len(floor)==4 and type(floor[0])is int and floor[0]>=minimum_epoch and all(sha(z)for z in floor[1:]),'receiver rollback floor')
        seen=x['seen'];require(type(seen)is list and len(seen)<=r.budget and len(seen)==len(set(seen))and all(sha(z)for z in seen),'receiver replay inventory')
        r.floor=tuple(floor)if floor is not None else None;r.seen=OrderedDict((z,None)for z in seen)
        require(r.checkpoint()==blob,'receiver replay framing');return r
    def allocation(self):return dict(replay_entries=len(self.seen),replay_budget=self.budget,modeled_bytes=64*len(self.seen)+128)
class Yellow(Receiver):
    def __init__(self,namespace,budget=128):super().__init__('Yellow',namespace,budget)
class Blue(Receiver):
    def __init__(self,namespace,budget=128):super().__init__('Blue',namespace,budget)

"""M366 optimistic cross-owner staged generation publication of detached M.
Rare coordinated source changes build/validate a fresh coherent owner from
a trusted current bundle, then swap one generation pointer under lock.
No partial publication on failure. Readers must use current() scope; no
hostile in-process mutation or production live owner replacement claim.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from hashlib import sha256
from threading import RLock
import secrets
from .knowledge_bundle import BundleOwners,seal_bundle,restore_bundle
from .corpus_context_bank import Packet,PackedPacket
from .typed_semantic_microzone import RelationSource
from .lexical_sense_authority import SenseRecord
from .fast_knowledge_fork import fork_knowledge
@dataclass(frozen=True)
class ObservedMutation:
    action:str
    record:object=None
    subject:str|None=None
    role:str|None=None
    target:str|None=None
    expected_source:str|None=None
@dataclass(frozen=True)
class StagedGeneration:
    token:str
    previous:str
    current:str
def generation(owners,encoder_pin):
    if type(owners)is not BundleOwners or owners.lexical.base is not owners.corpus or owners.lexical.composer is not owners.composer or owners.lexical.atlas.pin!=owners.typed.owner.atlas.pin:raise ValueError('coherent detached knowledge owners')
    with owners.lexical._lock,owners.corpus._lock,owners.typed._lock,owners.typed.owner._lock:
        l=owners.lexical.pin();p=owners.typed.owner.pin();c=owners.corpus.pin()
        if not owners.lexical.current(l) or p!=owners.typed._last:raise ValueError('out-of-band source publication')
        return sha256(repr((c,p,l,owners.composer.coordinate_pin,owners.lexical.atlas.pin,encoder_pin)).encode()).hexdigest()
class KnowledgeGenerationStore:
    def __init__(self,owners,keys,projection,context_weights,word_encoder,*,encoder_pin,fast_fork=False):
        if type(fast_fork)is not bool:raise ValueError('explicit fork policy')
        self._fast_fork=fast_fork;self._lock=RLock();self._owners=owners;self._keys=keys;self._projection=projection;self._weights=context_weights;self._encoder=word_encoder;self._encoder_pin=encoder_pin;self._pin=generation(owners,encoder_pin);self._pending=None
    def pin(self):
        with self._lock:return self._pin
    def _current(self,p):
        return p==self._pin and generation(self._owners,self._encoder_pin)==p
    @contextmanager
    def current(self,*,expected_pin):
        with self._lock:
            if not self._current(expected_pin):yield None;return
            owner=self._owners;yield owner
            if not self._current(expected_pin) or owner is not self._owners:raise RuntimeError('source changed inside current generation read scope')
    def prepare(self,plan,*,expected_pin):
        if type(plan)is not tuple or not 1<=len(plan)<=64 or any(type(x)is not ObservedMutation for x in plan):raise ValueError('bounded observed transaction plan')
        # Snapshot current coherent detached M. Expensive restore and staged
        # operations run outside publication lock; current readers keep M.
        with self._lock:
            if not self._current(expected_pin) or self._pending is not None:raise ValueError('current unstaged knowledge generation required')
            o=self._owners;atlas=o.lexical.atlas
            if self._fast_fork:q=fork_knowledge(o)
            else:blob,r=seal_bundle(o.corpus,o.typed,o.lexical,expected_corpus=o.corpus.pin(),expected_typed=o.typed.owner.pin(),expected_lexical=o.lexical.pin(),encoder_pin=self._encoder_pin)
        if not self._fast_fork:q=restore_bundle(blob,self._keys,self._projection,self._weights,atlas,self._encoder,expected=r,encoder_pin=self._encoder_pin)
        def sync():
            l=q.lexical.pin()
            if l.context!=q.corpus.pin():q.lexical.refresh_context(expected_pin=l)
        for op in plan:
            action=op.action;r=op.record
            if action=='corpus.add' and type(r) in (Packet,PackedPacket):q.corpus.add(r,expected_pin=q.corpus.pin())
            elif action=='corpus.revoke' and type(op.subject)is str:q.corpus.revoke(op.subject,expected_pin=q.corpus.pin())
            elif action=='corpus.replace' and type(r) in (Packet,PackedPacket) and type(op.subject)is str:q.corpus.replace(op.subject,r,expected_pin=q.corpus.pin(),expected_old=op.expected_source)
            elif action=='typed.admit' and type(r)is RelationSource:q.typed.admit(r,expected_pin=q.typed.owner.pin())
            elif action=='typed.replace' and type(r)is RelationSource:q.typed.replace(r,expected_pin=q.typed.owner.pin(),expected_source=op.expected_source)
            elif action=='typed.revoke':q.typed.revoke(op.subject,op.role,op.target,expected_pin=q.typed.owner.pin(),expected_source=op.expected_source)
            elif action=='lexical.admit' and type(r)is SenseRecord:sync();q.lexical.admit_source(r,expected_pin=q.lexical.pin())
            elif action=='lexical.replace' and type(r)is SenseRecord:sync();q.lexical.replace_source(r,expected_pin=q.lexical.pin(),expected_source=op.expected_source)
            elif action=='lexical.revoke' and type(op.subject)is str:sync();q.lexical.revoke(op.subject,expected_pin=q.lexical.pin(),expected_source=op.expected_source)
            else:raise ValueError('unsupported explicit observed mutation')
        sync();new=generation(q,self._encoder_pin)
        if new==expected_pin:raise ValueError('unchanged generation')
        with self._lock:
            if not self._current(expected_pin) or self._pending is not None:raise ValueError('original owner changed during staging')
            receipt=StagedGeneration(secrets.token_hex(16),expected_pin,new);self._pending=(receipt,q);return receipt
    def publish(self,receipt,*,expected_pin):
        with self._lock:
            if type(receipt)is not StagedGeneration or self._pending is None or self._pending[0]!=receipt or receipt.previous!=expected_pin or not self._current(expected_pin):raise ValueError('current staged generation required')
            q=self._pending[1]
            if generation(q,self._encoder_pin)!=receipt.current:raise ValueError('staged generation changed')
            self._owners=q;self._pin=receipt.current;self._pending=None;return self._pin
    def abort(self,receipt):
        with self._lock:
            if self._pending is None or self._pending[0]!=receipt:raise ValueError('current staged generation required')
            self._pending=None

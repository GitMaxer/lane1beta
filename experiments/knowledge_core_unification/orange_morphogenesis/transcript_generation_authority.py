"""M177 process-owned current transcript generation and bounded exact lease.
Full canonical source qualification once per issuance; generation and exact
receipt/request verification at tick boundary. Lock holds through a guarded
physical tick so retirement cannot overtake the qualified candidate.
No cross-process security or production activation claim.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock
from .active_demonstration_authority import DemonstrationAuthority,retire
from .demonstration_transcript import TranscriptReceipt,admit,resolve
from .intervention_geometry import _key,_pin

@dataclass(frozen=True)
class Generation:
    owner:str
    registry:str
    frames:str
    epoch:int

class TranscriptGenerationAuthority:
    __slots__=('__authority','__evidence','__pin','__cache','__lock')
    def __init__(self,owner,registry,evidence,frames,*,expected_owner,expected_registry,expected_frames):
        evidence=tuple(evidence)
        self.__evidence=deepcopy(evidence)
        self.__authority=DemonstrationAuthority(deepcopy(owner),deepcopy(registry),self.__evidence,deepcopy(frames),expected_owner=expected_owner,expected_registry=expected_registry,expected_frames=expected_frames)
        self.__pin=Generation(expected_owner,expected_registry,expected_frames,0);self.__cache={};self.__lock=Lock()
    def pin(self):
        with self.__lock:return self.__pin
    def _kw(self):
        p=self.__pin;return dict(expected_owner=p.owner,expected_registry=p.registry,expected_frames=p.frames)
    def issue(self,request,current_groups,observation_groups,*,min_participants,expected):
        with self.__lock:
            if expected!=self.__pin:return None
            r=admit(self.__authority,request,current_groups,observation_groups,min_participants=min_participants,**self._kw())
            if r is None:return None
            key=r.digest()
            if key not in self.__cache and len(self.__cache)>=4096:raise ValueError('bounded receipt cache')
            # Cache only canonical full-source receipts. Caller gets a copy.
            self.__cache[key]=deepcopy(r)
            return deepcopy(r)
    def accept(self,receipt,request,current_groups,observation_groups,*,min_participants,expected,expected_receipt):
        with self.__lock:
            if expected!=self.__pin:return None
            p=resolve(self.__authority,receipt,request,current_groups,observation_groups,min_participants=min_participants,expected_receipt=expected_receipt,**self._kw())
            if p is None:return None
            if expected_receipt not in self.__cache and len(self.__cache)>=4096:raise ValueError('bounded receipt cache')
            self.__cache[expected_receipt]=deepcopy(receipt);return p
    def _check(self,receipt,request,current_groups,observation_groups,min_participants,expected,expected_receipt):
        if expected!=self.__pin or type(receipt)is not TranscriptReceipt or type(expected_receipt)is not str:return False
        cached=self.__cache.get(expected_receipt)
        if cached is None or cached!=receipt or receipt._seal!=expected_receipt or receipt.digest()!=expected_receipt:return False
        try:req=_pin(('observed-request',_key(request)))
        except ValueError:return False
        return receipt.request_pin==req and receipt.current_groups==current_groups and receipt.observation_groups==observation_groups and type(min_participants)is int and receipt.min_participants==min_participants
    def check(self,receipt,request,current_groups,observation_groups,*,min_participants,expected,expected_receipt):
        with self.__lock:return self._check(receipt,request,current_groups,observation_groups,min_participants,expected,expected_receipt)
    @contextmanager
    def tick_guard(self,receipt,request,current_groups,observation_groups,*,min_participants,expected,expected_receipt):
        # Caller executes exactly its physical tick inside this scope, does
        # not invoke authority methods recursively or retain the bool.
        with self.__lock:
            yield self._check(receipt,request,current_groups,observation_groups,min_participants,expected,expected_receipt)
    def retire_frame(self,group,*,expected):
        with self.__lock:
            if expected!=self.__pin:raise ValueError('stale generation')
            a=self.__authority;p=self.__pin;f=retire(a.frames,group,expected=p.frames)
            q=Generation(p.owner,p.registry,f.digest(),p.epoch+1)
            new=DemonstrationAuthority(a.owner,a.registry,self.__evidence,f,expected_owner=q.owner,expected_registry=q.registry,expected_frames=q.frames)
            self.__authority=new;self.__pin=q;self.__cache.clear();return q
    def retire_chart(self,group,*,expected):
        with self.__lock:
            if expected!=self.__pin:raise ValueError('stale generation')
            a=self.__authority;p=self.__pin;o=a.owner.revoke(group,a.registry,expected_owner=p.owner,expected_registry=p.registry)
            q=Generation(o.digest(),p.registry,p.frames,p.epoch+1)
            new=DemonstrationAuthority(o,a.registry,self.__evidence,a.frames,expected_owner=q.owner,expected_registry=q.registry,expected_frames=q.frames)
            self.__authority=new;self.__pin=q;self.__cache.clear();return q

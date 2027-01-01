"""Bounded detached exact sparse absolute native projector columns; one owner scope."""
from contextlib import contextmanager
import weakref
from dataclasses import dataclass
from unittest.mock import patch
import torch
from native_flat_scope import require,t_sha
from transactional_retention import exec_id
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
_COINCIDENCE_PREDICT=CoincidenceLanguageLoop.predict

def reviewed_owner(loop):
    # Explicit reviewed concrete types only; no arbitrary subclass admission.
    if type(loop)is SpikingLanguageLoop:return loop.d_features==516
    return (type(loop)is CoincidenceLanguageLoop and loop.d_features==516
            and loop.architecture_id==CoincidenceLanguageLoop.ARCHITECTURE
            and CoincidenceLanguageLoop.predict is _COINCIDENCE_PREDICT
            and 'learn' not in CoincidenceLanguageLoop.__dict__)

def owner_guard_fields(loop):
    w=getattr(loop,'w_projector',None)
    return dict(concrete_type=type(loop).__name__,reviewed=reviewed_owner(loop),
                architecture=getattr(loop,'architecture_id',None),features=getattr(loop,'d_features',None),
                optimizer=getattr(loop,'projector_optimizer',None),decay=getattr(loop,'projector_weight_decay',None),
                tensor=isinstance(w,torch.Tensor),shape=list(w.shape)if isinstance(w,torch.Tensor)else None,
                dtype=str(w.dtype)if isinstance(w,torch.Tensor)else None,device=str(w.device)if isinstance(w,torch.Tensor)else None,
                contiguous=bool(w.is_contiguous())if isinstance(w,torch.Tensor)else False,
                tokens=len(getattr(loop,'token_ids',())),pending=loop in _PREDICTIONS)

@dataclass(frozen=True,eq=False)
class BankPermit:
    # The actual source adapter must be the issuer; isolated tests explicitly
    # supply synthetic proofs. Identity not inferred from W or logits.
    owner:object
    key:str
    source_id:str
    revision:int
    raw_sha:str
    fact_digest:str
    scope:object

class ExactSynapticBank:
    def __init__(self,loop,capacity=1024,max_banks=8):
        require(reviewed_owner(loop) and type(capacity)is int and 1<=capacity<=4096
                and loop.projector_optimizer=='sgd' and loop.projector_weight_decay==0.
                and isinstance(loop.w_projector,torch.Tensor)and loop.w_projector.dtype==torch.float32
                and loop.w_projector.device.type=='cpu' and loop.w_projector.is_contiguous() and loop.w_projector.shape==(516,50257)
                and len(loop.token_ids)==50257 and loop.token_to_col=={t:i for i,t in enumerate(loop.token_ids)} and loop not in _PREDICTIONS and type(max_banks)is int and 1<=max_banks<=16,
                'exact quiescent full native SGD projector owner')
        self.loop=loop;self.ref=weakref.ref(loop);self.base=loop.w_projector
        self.base_sha=t_sha(self.base);self.token_order=tuple(loop.token_ids);self.capacity=capacity
        self.execution=exec_id();self.banks={};self.max_banks=max_banks;self.active=False;self.closed=False;self.receipts=[];self.commits=0
    def _identity(self):
        require(not self.closed and self.execution==exec_id()and self.loop is self.ref()
                and reviewed_owner(self.loop) and tuple(self.loop.token_ids)==self.token_order and self.loop.projector_optimizer=='sgd'
                and self.loop.projector_weight_decay==0.,'exact original native bank owner/order')
    def _base(self):
        self._identity();require(self.loop.w_projector is self.base and t_sha(self.base)==self.base_sha,
                                'original exact shared projector')
    def _restore(self,key):
        x=self.base.detach().clone();r=self.banks.get(key)
        if r is not None:
            cols,w,pin=r
            require(t_sha(cols)==pin[0]and t_sha(w)==pin[1],'exact bank payload')
            x[:,cols]=w
            require(t_sha(x)==pin[2],'exact rematerialized physical W')
        return x
    def _extract(self,work):
        require(work.dtype==self.base.dtype and work.shape==self.base.shape and work.is_contiguous()
                and bool(torch.isfinite(work).all()),'actual native finite projector')
        changed=(work.view(torch.int32)!=self.base.view(torch.int32)).any(dim=0)
        cols=torch.where(changed)[0].contiguous()
        require(len(cols)<=self.capacity,'explicit local native column capacity')
        w=work[:,cols].detach().contiguous().clone()
        re=self.base.detach().clone();re[:,cols]=w
        pin=(t_sha(cols),t_sha(w),t_sha(work))
        require(t_sha(re)==pin[2],'bit exact absolute changed-column reconstruction')
        return cols,w,pin
    @contextmanager
    def scope(self,key,permit,supplier,*,writing=False):
        self._base()
        require(not self.active and self.loop not in _PREDICTIONS and type(key)is str and len(key)<=128
                and type(permit)is BankPermit and permit.owner is self.loop and permit.key==key
                and type(permit.source_id)is str and permit.source_id and type(permit.revision)is int and permit.revision>=0
                and type(permit.raw_sha)is str and len(permit.raw_sha)==64 and type(permit.fact_digest)is str and len(permit.fact_digest)==64
                and permit.scope is not None and supplier() is permit,'explicit current exact source scope')
        require(not writing or key in self.banks or len(self.banks)<self.max_banks,'bounded number of native source banks')
        loop=self.loop;orig=self.base;work=self._restore(key);self.active=True
        old_predict=SpikingLanguageLoop.predict;old_learn=SpikingLanguageLoop.learn
        def current():
            self._identity();require(loop.w_projector is work and supplier() is permit,'stale source before native bank access')
        def predict(owner,*args,**kw):
            if owner is loop:current()
            return old_predict(owner,*args,**kw)
        def learn(owner,*args,**kw):
            if owner is loop:
                current();require(writing,'read-only source bank cannot learn')
            return old_learn(owner,*args,**kw)
        before=t_sha(work);new=None
        loop.w_projector=work
        try:
            with patch.object(SpikingLanguageLoop,'predict',predict),patch.object(SpikingLanguageLoop,'learn',learn):
                yield work
            current();require(loop not in _PREDICTIONS,'unconsumed native prediction cannot publish bank')
            require(t_sha(orig)==self.base_sha,'shared native base remained exact')
            if writing:new=self._extract(work)
            else:require(t_sha(work)==before,'exact read-only private projector')
        finally:
            # There was no entry credit. On a failed active scope, an
            # outstanding work-projector receipt cannot outlive its owner.
            if loop in _PREDICTIONS:_PREDICTIONS.pop(loop)
            loop.w_projector=orig;self.active=False
        self._base()
        if writing:
            require(new is not None and supplier() is permit,'current source at bank publication')
            self.banks[key]=new;self.commits+=1;self.receipts.append(dict(key=key,source=permit.source_id,revision=permit.revision,raw_sha=permit.raw_sha,fact_digest=permit.fact_digest,
                columns=len(new[0]),before_W=before,after_W=new[2][2],payload_bytes=new[0].numel()*new[0].element_size()+new[1].numel()*new[1].element_size()))
            if len(self.receipts)>64:self.receipts.pop(0)
    def close(self):
        self._base();require(not self.active,'active source bank cannot close');self.closed=True

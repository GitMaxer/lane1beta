"""Exact Blue01 transport using canonical source-qualified residual."""
import inspect
from transport import ContextTransport as Original,require,sha_file,FLAT_SHA,valid
CONTROLLER_SHA="9c954806588a0e195f1ca808b4962aefee7625c07438ec0867b603032882e0cb"
SUPPORT_SHA="f74ac17b7579b4b894eb529f5a558fa00eff9d7a8de8bc1c52222906d62bd5ad"
class ContextTransport(Original):
    def __init__(self,controller,mode,emit):
        require(mode in ('off','context','sham'),'mode')
        self.controller=controller;self.core=controller.core;self.mode=mode;self.emit=emit
        self.captures=[];self.active=False;self.in_token=False
        require(controller.mode=='stable_role','requires stable role anchor, not role-neutral control')
        if mode!='off':
            import alias_support as sc
            from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
            require(sha_file(inspect.getsourcefile(type(self.core)))==FLAT_SHA,'exact core source required')
            require(sha_file(inspect.getsourcefile(type(controller)))==CONTROLLER_SHA,'exact stable role controller required')
            require(sha_file(sc.__file__)==SUPPORT_SHA,'exact source geometry required')
            self.sc=sc;self.decoder=_GPT2_BYTE_DECODER
    def _both(self):
        both=super()._both()
        return both if both is not None and all(self.controller.writer.scope.canonical_key(x)is not None for x in both)else None
    def _capture(self,q,decision):
        c=self.controller;both=self._both()
        if not decision.authority or decision.receipt is None or both is None:return
        require(len(self.captures)<32,'context capture budget')
        _,g=self.sc.address(self.core,c.event,c.prompt_ids,q,self.decoder,c.receipt,c.writer.registry,c.writer.ledger,sham=False)
        r=g['residual'].detach().clone();require(valid(r),'actual contextual source residual')
        self.captures.append((decision,both,r))

"""Same transport algorithm with specifically typed facet controller/source pins."""
import inspect
from transport import ContextTransport as Original,require,sha_file,FLAT_SHA
CONTROLLER_SHA="1e469fa85127089577d0e7ff8c0accb90c4a7c865c97ead159fa2f7776b4b286"
SUPPORT_SHA="666215fd5ac441904a40faee4c7132c98b229a28b7f7365b48bcec93892efc8c"
class ContextTransport(Original):
    def __init__(self,controller,mode,emit):
        require(mode in ('off','context','sham'),'mode')
        self.controller=controller;self.core=controller.core;self.mode=mode;self.emit=emit
        self.captures=[];self.active=False;self.in_token=False
        require(controller.mode=='stable_role','requires stable role anchor, not role-neutral control')
        if mode!='off':
            import facet_support as sc
            from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
            require(sha_file(inspect.getsourcefile(type(self.core)))==FLAT_SHA,'exact core source required')
            require(sha_file(inspect.getsourcefile(type(controller)))==CONTROLLER_SHA,'exact stable role controller required')
            require(sha_file(sc.__file__)==SUPPORT_SHA,'exact source geometry required')
            self.sc=sc;self.decoder=_GPT2_BYTE_DECODER

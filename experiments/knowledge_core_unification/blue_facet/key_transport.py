"""Same transport algorithm with specifically typed facet controller/source pins."""
import inspect
from transport import ContextTransport as Original,require,sha_file,FLAT_SHA
CONTROLLER_SHA="005fc8017d52e24b9c1240bc30cb06edce0991430587efea8b93c4ec36867c18"
SUPPORT_SHA="055ca304dffc375f676da5fbf3be5f2804ea57f85de4b319bf147c0e6a0d8abc"
class ContextTransport(Original):
    def __init__(self,controller,mode,emit):
        require(mode in ('off','context','sham'),'mode')
        self.controller=controller;self.core=controller.core;self.mode=mode;self.emit=emit
        self.captures=[];self.active=False;self.in_token=False
        require(controller.mode=='stable_role','requires stable role anchor, not role-neutral control')
        if mode!='off':
            import key_support as sc
            from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
            require(sha_file(inspect.getsourcefile(type(self.core)))==FLAT_SHA,'exact core source required')
            require(sha_file(inspect.getsourcefile(type(controller)))==CONTROLLER_SHA,'exact stable role controller required')
            require(sha_file(sc.__file__)==SUPPORT_SHA,'exact source geometry required')
            self.sc=sc;self.decoder=_GPT2_BYTE_DECODER

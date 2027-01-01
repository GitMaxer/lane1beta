import tempfile
from pathlib import Path
import torch
from .native_operator_checkpoint import persist_current_owner,data_sha256

class Owner:
    def __init__(self):self.state={'tensor':torch.arange(16,dtype=torch.float32),'provenance':[{'observed_at':'2027-01-01T05:30:01Z'}]}
    def export_runtime_state(self):return {'tensor':self.state['tensor'].clone(),'provenance':[dict(x)for x in self.state['provenance']]}
    def load_runtime_state(self,s,**kw):self.state=s

def test_exact_local_checkpoint_and_overwrite_refusal():
    owner=Owner();pin=data_sha256(owner.export_runtime_state())
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'own.pt';q=persist_current_owner(owner,path)
        assert q['owner_pin']==pin and q['restored_exact'] and q['serialized_exact'] and q['file_bytes']>0
        assert data_sha256(owner.export_runtime_state())==pin
        try:persist_current_owner(owner,path)
        except RuntimeError:pass
        else:raise AssertionError('checkpoint overwrite admitted')

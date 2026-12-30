"""Wave5 local snapshot isolation only; no external authority or runtime permit."""
from dataclasses import dataclass
import hashlib,json
from compression import consolidated_cells
_MAX=64*1024*1024
def sha(data):return hashlib.sha256(data).hexdigest()
@dataclass(frozen=True)
class Snapshot:
    payload: bytes
    digest: str
    @property
    def execution_permitted(self):return False
    def read(self):
        if type(self.payload) is not bytes or len(self.payload)>_MAX or sha(self.payload)!=self.digest:raise ValueError("invalid isolated snapshot receipt")
        value=json.loads(self.payload)
        if value.get("runtime_authority") is not False or any(v.get("runtime_authority") is not False for v in value["cells"].values()):
            raise ValueError("no runtime authority permitted")
        return value
def isolate(primary,storage):
    value=consolidated_cells(primary,storage)
    data=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if len(data)>_MAX:raise ValueError("compact snapshot cap")
    s=Snapshot(data,sha(data));s.read();return s

"""Read-only, pinned composition of raw source authority and derived sparse query index.
The only receiver change is a private positive-query dispatch seam. This loader
is an experimental reproducibility harness, not a production plugin system.
"""
from pathlib import Path
from hashlib import sha256
from types import ModuleType
import sys
import json
from dataclasses import asdict
from collections import Counter
import knowledge_core
import indexed_core

BRIDGE_SHA="85a905fed12b42d48d38548affef5b7075b3aacfbaf1b0d61fd8d3e71b78f5f1"
INDEX_SHA="c4d767f0e1eebe348335df147865e40c885ee46587f8f3d16ca2ad2570320971"
CORE_SHA="c96a45a15f265ae4cc5ee1e676390fcc96760e818d629e1983e7529c0802b8d2"
def checked(path,want):
    b=Path(path).read_bytes()
    if sha256(b).hexdigest()!=want:raise RuntimeError("unreviewed source: "+Path(path).name)
    return b
def load_receiver(path):
    checked(indexed_core.__file__,INDEX_SHA);checked(knowledge_core.__file__,CORE_SHA)
    src=checked(path,BRIDGE_SHA).decode("utf-8")
    a="    def ask(self,query_id,raw,edit_depth=2):"
    b="        ans=k.query(scope,tuple(cues),target)"
    if src.count(a)!=1 or src.count(b)!=1:raise RuntimeError("dispatch seam changed")
    patched=src.replace(a,"    def _query_current(self,k,scope,cues,target):\n        return k.query(scope,cues,target)\n"+a).replace(b,"        ans=self._query_current(k,scope,tuple(cues),target)")
    mod=ModuleType("raw_bridge_indexed_receiver")
    mod.__file__=str(path)
    sys.modules[mod.__name__]=mod
    exec(compile(patched,str(path),"exec"),mod.__dict__)
    return mod,sha256(patched.encode()).hexdigest()

def indexed_receiver(mod,shadow=False):
    """One current authoritative KnowledgeCore. The index is derived only.
    shadow compares same-owner index-FIRST Answer to ordinary reference and
    records it; no fallback or dual authority on mismatch.
    """
    class IndexedRawRoleCore(mod.RawRoleCore):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self._index=None;self._index_epoch=None;self.audit=[];self.index_builds=0
        def _query_current(self,k,scope,cues,target):
            if type(k)is not knowledge_core.KnowledgeCore:raise TypeError("exact projection owner")
            if self._projection_cache is None or self._projection_cache[0]!=self.epoch or self._projection_cache[1][0] is not k:
                raise RuntimeError("stale raw projection")
            if self._index is None or self._index.owner is not k or self._index_epoch!=self.epoch:
                self._index=indexed_core.IndexedKnowledge(k);self._index_epoch=self.epoch;self.index_builds+=1
            r=self._index.query(scope,cues,target)
            if shadow:
                reference=k.query(scope,cues,target)
                if r!=reference or mod.canonical(asdict(r))!=mod.canonical(asdict(reference)):raise AssertionError({"indexed":asdict(r),"reference":asdict(reference),"scope":scope})
                # Exact source proof, ranking, positions and native direction:
                # complete dataclass parity, not merely winner/status.
                self.audit.append({"epoch":self.epoch,"build":self.index_builds,"scope":scope,
                    "query_id":cues[0].query_id,"target_role":target,"result":asdict(r),
                    "current_events":len(k.witnesses.events),"current_scope_epoch":k.epochs[scope]})
            return r
    return IndexedRawRoleCore

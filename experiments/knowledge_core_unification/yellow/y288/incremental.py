"""Optional source-page incremental HKB dynamic gateway with conservative fallback."""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.body import _receipt
from ..y224.batch import recover_many
from ..y258.refresh import _page_pin
from ..y276.bank import canonical,digest
from ..y286.bridge import Bridge

def signatures(m,keys):
    """Fingerprint current page, anchor, all event variants and actual parsed annotations.

    No caller-provided changed-key list. Missing slot is an explicit marker.
    Actual body is a single writer; this is not authenticated external authority.
    """
    body=m.owner;wanted=set(keys);pages={}
    for page in m.pages:
        selected=[s.key for s in page.slots if s.key in wanted]
        if selected:
            p=_page_pin(page)
            for k in selected:
                if k in pages:raise ValueError('duplicate source slot')
                pages[k]=p
    caps=dict(namespace=body._owner.namespace,roles=sorted(body.roles.items()),parameters=[asdict(v) for _,v in sorted(body.parameters.items())],
              minimum=body._minimum,fast=body._fast,deep=body._deep,codec=body._codec,width=m.width,seed=m.seed,predicates=m.predicates)
    out={}
    for k in keys:
        events=[]
        for eid,count in sorted(body._postings.get(k[:6],{}).items()):
            ev=body._atlas.event(body._owner,eid);members=body._members_of(ev)
            variants=[dict(groups=v.groups,roles=[(r,a.namespace,a.opaque_id,a.digest) for r,a in v.roles]) for v in ev.variants]
            events.append(dict(id=eid,posting_count=count,total=body._counts[eid],status=ev.status,variants=variants,
                               members=sorted([(_receipt(pin),asdict(row)) for pin,row in members],key=lambda v:v[0])))
        anchor=body._anchors[k[5]]
        out[k]=digest(canonical(dict(scope=caps,address=k,anchor=[anchor.namespace,anchor.opaque_id,anchor.digest],page=pages.get(k),events=events)))
    return out

def requalify(m,keys):
    """Decode each requested page at most once; independently re-read exact facts."""
    out={};batch=recover_many(m,tuple(keys));slots={s.key:s for page in m.pages for s in page.slots}
    for k,(status,q) in zip(keys,batch.rows,strict=True):
        proof=None
        if status=='recovered' and q is not None:
            f=factual(m.owner,_probe(k))
            if f.evidence.status=='observed' and f.paired.rows and not f.conflict_mask and k in slots and slots[k].proof==sha256(encode(f.evidence.pins)).hexdigest():
                if tuple((a,b) for a,b,_ in q.rows)==tuple((a,b) for a,b,_ in f.paired.rows) and np.allclose(values(q),values(f.paired),rtol=0.,atol=1e-8):
                    proof=digest(canonical(dict(address=k,pins=f.evidence.pins,field=f.paired.rows)))
        out[k]=proof
    return out,batch.decoded_pages

class IncrementalBridge(Bridge):
    """Bridge with exact source inventory/page reuse; never reissues a stale plan."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self._signatures={}
    def admit(self,role,key,revision,capture_proof,capture_pins,physical_pin,x,y,*,expected_root):
        with self._lock:
            self._current();key=tuple(key);sig=signatures(self._memory,(key,))[key]
            root=super().admit(role,key,revision,capture_proof,capture_pins,physical_pin,x,y,expected_root=expected_root)
            self._signatures[key]=sig;return root
    def refresh(self,memory):
        with self._lock:
            old=self._memory
            if type(memory) is not Memory or memory.owner is not self._body or (memory.width,memory.seed,memory.predicates)!=(old.width,old.seed,old.predicates) or not memory.current() or not memory.content_current():raise ValueError('current same-layout HKB')
            if not old.content_current():raise ValueError('corrupt prior HKB generation')
            if memory.epoch==old.epoch and memory.generation==old.generation:return dict(revoked=0,preserved=sum(e['active'] for e in self._entries.values()),roots=self.roots(),fact_rechecks=0,decoded_pages=0,reused_keys=0)
            epoch=memory.epoch
            keys=tuple(sorted({e['key'] for e in self._entries.values() if e['active']}))
            sigs=signatures(memory,keys);changed=tuple(k for k in keys if sigs[k]!=self._signatures.get(k))
            verified,decoded=requalify(memory,changed);bad=[];preserved=0
            for (r,s),e in self._entries.items():
                if not e['active']:continue
                k=e['key']
                if k in verified and verified[k]!=e['proof']:bad.append((r,s,e))
                else:preserved+=1
            if not memory.current() or epoch!=self._body._atlas.epoch:raise ValueError('concurrent source update')
            staged=self._roles.copy();entries=self._entries.copy()
            for r,s,e in bad:
                if staged[r] is self._roles[r]:staged[r]=self._fork(self._roles[r])
                m=staged[r];m.revoke(s,e['revision'],e['receipt'],expected_root=m.root);entries[(r,s)]={**e,'active':False}
            if not memory.current() or epoch!=self._body._atlas.epoch:raise ValueError('concurrent source update')
            self._roles,self._entries,self._memory=staged,entries,memory
            self._signatures={k:sigs[k] for k in {e['key'] for e in entries.values() if e['active']}}
            self._issued.clear()
            return dict(revoked=len(bad),preserved=preserved,roots=self.roots(),fact_rechecks=len(changed),decoded_pages=decoded,reused_keys=len(keys)-len(changed))

"""Atomic source-batch acquisition of exact HKB-qualified historical trajectories."""
from __future__ import annotations
import json
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import encode
from ..y224.batch import recover_many
from ..y276.bank import canonical,digest
from ..y288.incremental import signatures
from ..y290.codec import pack
from ..y291.qualified_archive import Archive

def qualified_many(memory,keys):
    if type(memory) is not Memory or not memory.current() or not memory.content_current():raise ValueError('HKB generation')
    keys=tuple(keys)
    if not keys or len(set(keys))!=len(keys):raise ValueError('duplicate/empty keys')
    batch=recover_many(memory,keys);wanted=set(keys);slots={}
    for page in memory.pages:
        for slot in page.slots:
            if slot.key in wanted:
                if slot.key in slots:raise ValueError('duplicate slot')
                slots[slot.key]=slot
    out={}
    for k,(status,q) in zip(keys,batch.rows,strict=True):
        f=factual(memory.owner,_probe(k))
        if status!='recovered' or q is None or f.evidence.status!='observed' or not f.paired.rows or f.conflict_mask or k not in slots:raise ValueError('unqualified source')
        if slots[k].proof!=sha256(encode(f.evidence.pins)).hexdigest() or tuple((a,b) for a,b,_ in q.rows)!=tuple((a,b) for a,b,_ in f.paired.rows):raise ValueError('source facet/slot mismatch')
        if not np.allclose(values(q),values(f.paired),rtol=0.,atol=1e-8):raise ValueError('factual/recovered discrepancy')
        p=digest(canonical(dict(address=k,pins=f.evidence.pins,field=f.paired.rows)))
        out[k]=(p,tuple(f.evidence.pins))
    if not memory.current():raise ValueError('source changed')
    return out,batch.decoded_pages

class BatchArchive(Archive):
    def admit_many(self,operations,*,expected_root):
        """One current HKB epoch, one root publication, no partial admission.

        Operations have the same externally audited capture tuple as Archive.admit;
        every unique source must qualify, even if a later record fails.
        """
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root:raise ValueError('stale archive root')
            operations=tuple(operations)
            if not 1<=len(operations)<=4096:raise ValueError('batch size')
            keys=tuple(tuple(v[0]) for v in operations)
            if len(keys)!=len(set(keys)):raise ValueError('duplicate source in atomic batch')
            verified,pages=qualified_many(self._memory,keys);sig=signatures(self._memory,keys)
            entries=self._entries.copy();sigs=self._sigs.copy();out={};count=0
            for key,(_,revision,capture_proof,capture_pins,records) in zip(keys,operations,strict=True):
                p,pins=verified[key]
                if p!=capture_proof or canonical(pins)!=canonical(capture_pins):raise ValueError('source proof')
                old=entries.get(key);expected=0 if old is None else old['revision']+1
                if type(revision) is not int or revision!=expected:raise ValueError('source revision')
                new={}
                for meta,raw,gated,winners,physical_pin in records:
                    if not isinstance(meta,dict) or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('physical pin')
                    if any(canonical(meta.get(k))!=canonical(v) for k,v in dict(owner=self._native,encoder=self._encoder,source=key[5],pins=pins).items()):raise ValueError('foreign record scope')
                    m=json.loads(canonical(meta));rid=digest(canonical(m))
                    if rid in new:raise ValueError('duplicate trajectory')
                    blob=pack(raw,gated,winners,m);pin=digest(canonical([p,physical_pin,digest(blob)]))
                    new[rid]=dict(meta=m,blob=blob,pin=pin);count+=1
                if not new:raise ValueError('empty source')
                entries[key]=dict(revision=revision,proof=p,active=True,records=new);sigs[key]=sig[key];out[key]=tuple(new)
            root=self._seal(entries)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            self._entries,self._root,self._sigs,self._issued=entries,root,sigs,None
            return dict(records=out,decoded_pages=pages,trajectories=count)

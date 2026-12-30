"""Detached exact scoped MAP factor batching, not a native hook or authority."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import numpy as np
import bounded_factor as previous
h=previous.h

PREVIOUS_SHA='c103dc52c07a6de7bf270226dc5397815ff5bc496d5d439bf8e55fa1f5508e43'
_SIGN_TRANSLATE=bytes([255,1]+list(range(2,256)))


def _sign_pack(v):
    return np.packbits(v>0,bitorder='little').tobytes()


def _xnor(a,b,dim):
    """+1 maps to bit1. Product is equality/XNOR. Tail MUST be zero."""
    return (~(int.from_bytes(a,'little')^int.from_bytes(b,'little'))&((1<<dim)-1)).to_bytes((dim+7)//8,'little')


def _unpack_one(packed,dim):
    u=np.unpackbits(np.frombuffer(packed,dtype=np.uint8),count=dim,bitorder='little')
    if dim<=2048:return u.tobytes().translate(_SIGN_TRANSLATE)
    u*=np.uint8(2);u-=np.uint8(1);return u.tobytes()

def _unpack_many(rows,dim):
    if not rows:return ()
    if len(rows)==1:return (_unpack_one(rows[0],dim),)
    # Entire requested logical matrix is separately bounded before any use.
    a=np.frombuffer(b''.join(rows),dtype=np.uint8).reshape(len(rows),(dim+7)//8)
    u=np.unpackbits(a,axis=1,count=dim,bitorder='little')
    u*=np.uint8(2);u-=np.uint8(1) # 255 == int8(-1), no intermediate float
    return tuple(row.tobytes() for row in u)


def _observation_sha_after_validation(obs):
    """EXACT pinned typed_geometry Observation.receipt_sha canonical body.

    Call only after donor Binding.explicit validated this immutable Observation
    in the SAME synchronous operation. Avoid the donor's redundant second
    full field/span validation, not current source or any field check. This
    cannot be exposed as source authority and is compared to original receipts.
    """
    sp=lambda q:None if q is None else [q.start,q.end]
    return h.tg.sha(h.tg.canon({'source_id':obs.source_id,'revision':obs.revision,'raw_sha':h.tg.sha(obs.raw),
        'identity':sp(obs.identity),'a':[[f.axis,sp(f.span),f.low,f.high,f.unit,f.kind]for f in obs.a],
        'b':[[f.axis,f.label,f.present,sp(f.span)]for f in obs.b],'role':sp(obs.role),
        'context':[sp(q)for q in obs.context],'path':[sp(q)for q in obs.path]}))


class BatchFactor(previous.BoundedFactor):
    """Trusted detached exact donor adapter, synchronous owner scope. Batch receipt
    issuance is all-or-nothing for local cache state. Foreign threads/tasks/PID,
    invalid prior source, stale claim and corrupt cache fail before any result.
    No cross-batch receipt reuse, per-occurrence source validation even aliases.
    """
    def __init__(self,binding,seed,dim,*,max_entries=128,max_bytes=65536,max_batch=256,max_stage_bytes=8388608):
        h.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest()==PREVIOUS_SHA,'exact prior bounded factor')
        h.require(type(max_batch)is int and 1<=max_batch<=1024 and type(max_stage_bytes)is int and 1<=max_stage_bytes<=67108864,'bounded batch')
        super().__init__(binding,seed,dim,max_entries=max_entries,max_bytes=max_bytes)
        self._batch_limit=max_batch;self._stage_limit=max_stage_bytes;self._refpack=None
    def close(self):
        super().close();self._refpack=None
    def _ref(self):
        if self.reference is None:return None
        if self._refpack is not None:
            packed,digest=self._refpack
            h.require(hashlib.sha256(packed).digest()==digest,'reference packed corruption')
            return self._refpack
        a=_sign_pack(h.atom(self.seed,self.dim,self.reference));return (a,hashlib.sha256(a).digest())
    def stats(self):
        s=super().stats();s['reference_packed_bytes']=len(self._refpack[0]) if self._refpack else 0;s['reference_digest_bytes']=32 if self._refpack else 0;return s
    def issue_many(self,rows):
        self._live()
        # Do not materialize arbitrary iterables or accept mutable list subclasses.
        h.require(type(rows) in (tuple,list) and 0<len(rows)<=self._batch_limit,'bounded explicit source batch')
        rows=tuple(rows[:self._batch_limit+1]);n=len(rows)
        h.require(0<n<=self._batch_limit and n*self.dim<=self._stage_limit,'bounded raw factor payload')
        h.require(all(type(row)is tuple and len(row)==2 for row in rows),'(observation,pin) tuple required')
        # Independent exact current authority checks before reading derived cache.
        resolved=[];digest_by_object={}
        for obs,pin in rows:
            r=self._resolve(obs,pin)  # independently current for EACH occurrence
            # Exact immutable same Observation object memo is only canonical byte
            # hashing, never source authority reuse or identity inference.
            key=id(obs);memo=digest_by_object.get(key)
            if memo is None:
                memo=(obs,_observation_sha_after_validation(obs));digest_by_object[key]=memo
            h.require(memo[0] is obs,'same immutable source observation object')
            resolved.append((obs,pin,r,memo[1]))
        new_ref=self._ref()
        keys=tuple((r.authorized_digest,self.reference)for _,_,r,_ in resolved)
        if all(key in self._packed for key in keys):
            # Exact all-hit plan requires no full cache copy and no scan of
            # unrelated inventory. Chronological LRU only changes after every
            # requested packed factor passes the independent raw SHA check.
            packed_items=tuple(self._packed[key]for key in keys)
            unique=tuple(dict.fromkeys(p for p,_ in packed_items))
            dec={p:(v,hashlib.sha256(v).digest()) for p,v in zip(unique,_unpack_many(unique,self.dim))}
            out=[]
            for (obs,pin,r,obs_sha),(packed,expected) in zip(resolved,packed_items):
                raw,digest=dec[packed];h.require(expected==digest,'derived factor corruption')
                out.append(h.FactorReceipt(self._seal,pin,obs_sha,r.authorized_digest,r.pin_sha,self.reference,raw,digest.hex()))
            for key in keys:self._packed.move_to_end(key)
            self._refpack=new_ref;self._hit+=len(keys);self._issued=True
            return tuple(out)
        stage=OrderedDict(self._packed)
        # Local staging simulates scalar chronological LRU, including repeated key after eviction.
        nh=nm=ne=0;plans=[];unique=OrderedDict()
        for obs,pin,r,obs_sha in resolved:
            key=(r.authorized_digest,self.reference)
            item=stage.get(key)
            if item is not None:
                packed,expected=item;stage.move_to_end(key);nh+=1
            else:
                packed=_sign_pack(h.atom(self.seed,self.dim,r.authorized_digest))
                if new_ref is not None:packed=_xnor(packed,new_ref[0],self.dim)
                expected=None;nm+=1
                if self._slots:
                    if len(stage)>=self._slots:stage.popitem(last=False);ne+=1
                    stage[key]=(packed,expected)
            # Deduplicate arithmetic bytes only, not source proofs or output identities.
            if packed not in unique:unique[packed]=None
            plans.append((obs,pin,r,obs_sha,packed,expected))
        decoded=_unpack_many(tuple(unique),self.dim)
        for packed,raw in zip(unique,decoded):unique[packed]=(raw,hashlib.sha256(raw).digest())
        out=[]
        for obs,pin,r,obs_sha,packed,expected in plans:
            raw,digest=unique[packed]
            h.require(expected is None or expected==digest,'derived factor corruption')
            out.append(h.FactorReceipt(self._seal,pin,obs_sha,r.authorized_digest,r.pin_sha,self.reference,raw,digest.hex()))
        # All local derived entries validated; nothing published on error.
        for key,(packed,digest) in tuple(stage.items()):
            if digest is None:stage[key]=(packed,unique[packed][1])
        self._packed=stage;self._refpack=new_ref;self._hit+=nh;self._miss+=nm;self._evicted+=ne;self._issued=True
        return tuple(out)
    def issue(self,obs,pin):
        """Single occurrence fast path avoids copying an entire bounded LRU."""
        self._live();h.require(self.dim<=self._stage_limit,'bounded raw factor payload')
        r=self._resolve(obs,pin);obs_sha=_observation_sha_after_validation(obs)
        new_ref=self._ref();key=(r.authorized_digest,self.reference)
        old=self._packed.get(key)
        if old is not None:
            packed,expected=old
        else:
            packed=_sign_pack(h.atom(self.seed,self.dim,r.authorized_digest))
            if new_ref is not None:packed=_xnor(packed,new_ref[0],self.dim)
            expected=None
        raw=_unpack_one(packed,self.dim);digest=hashlib.sha256(raw).digest()
        h.require(expected is None or expected==digest,'derived factor corruption')
        out=h.FactorReceipt(self._seal,pin,obs_sha,r.authorized_digest,r.pin_sha,self.reference,raw,digest.hex())
        # Source check, full expected integrity and receipt creation succeeded.
        if old is not None:self._packed.move_to_end(key);self._hit+=1
        else:
            self._miss+=1
            if self._slots:
                if len(self._packed)>=self._slots:self._packed.popitem(last=False);self._evicted+=1
                self._packed[key]=(packed,digest)
        self._refpack=new_ref;self._issued=True
        return out

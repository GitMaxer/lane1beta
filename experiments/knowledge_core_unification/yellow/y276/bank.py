"""Owner-local exact content sharing; source lineage remains independent."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
from threading import RLock
import json,struct
import numpy as np
MAGIC=b'Y276v1\0'
MAGIC2=b'Y276v2\0'
MAX_FRAMES=65536
MAX_MANIFEST=32*1024*1024

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(b):return sha256(b).hexdigest()

def validate_frames(v,w):
    a=np.asarray(v);w=np.asarray(w)
    if a.ndim!=2 or a.shape[1]!=256 or a.dtype!=np.dtype('<f4') or not 1<=len(a)<=MAX_FRAMES or not np.isfinite(a).all() or w.shape!=(len(a),) or w.dtype.kind not in 'iu' or np.any((w<0)|(w>128)):raise ValueError('native frames')
    a=np.ascontiguousarray(a,dtype='<f4');w=np.ascontiguousarray(w,dtype='u1')
    if np.any(a[w==0].view('<u4')!=0):raise ValueError('nonzero silent bytes')
    return a,w

class Bank:
    """One current owner scope, immutable byte blocks, explicit logical generations.

    In-memory copy-on-write transaction; not a distributed/secure deletion protocol.
    The caller must independently verify current owner and source receipts.
    """
    def __init__(self,owner,encoder,*,commitment='flat-v1'):
        if not isinstance(owner,str) or not owner or not isinstance(encoder,str) or not encoder:raise ValueError('owner and encoder')
        if commitment not in ('flat-v1','patricia-v1'):raise ValueError('commitment version')
        self.owner=owner;self.encoder=encoder;self.commitment=commitment;self._sources={};self._blocks={};self._refs=Counter();self._lock=RLock();self._tree=None
        self._root=self._seal(self._sources)
    @property
    def root(self):return self._root
    def _seal(self,sources):
        if self.commitment=='patricia-v1':
            from ..y277.trie import independent_root
            return independent_root(sources,self.owner,self.encoder)
        return digest(canonical(dict(owner=self.owner,encoder=self.encoder,sources=sources)))
    def _publish(self,sources,blocks,refs,source):
        if self.commitment=='patricia-v1':
            from ..y277.trie import put,tree_root
            tree,_=put(self._tree,source,sources[source]);root=tree_root(tree,self.owner,self.encoder)
        else:
            tree=None;root=self._seal(sources)
        # Caller holds the transaction lock; no assignment before hashes succeed.
        self._sources,self._blocks,self._refs,self._root,self._tree=sources,blocks,refs,root,tree
        return root
    def source_proof(self,source,*,expected_root):
        with self._lock:
            self._require(expected_root)
            if self.commitment!='patricia-v1':raise ValueError('source proofs require Patricia commitment')
            from ..y277.trie import proof
            return proof(self._tree,source)
    def _require(self,root):
        if root!=self._root:raise ValueError('stale bank root')
    def replace(self,source,revision,meta,records,*,expected_root):
        """Whole source revision; stage all before updating current state."""
        with self._lock:
            self._require(expected_root)
            if not isinstance(source,str) or not source or not isinstance(revision,int) or revision<0 or not isinstance(meta,dict) or not meta.get('pins'):raise ValueError('source evidence')
            old=self._sources.get(source);expected=0 if old is None else old['revision']+1
            if revision!=expected:raise ValueError('source revision')
            # Do not keep mutable caller references.
            sm=json.loads(canonical(meta));new={};blocks=self._blocks.copy();refs=self._refs.copy()
            for rm,v,w in records:
                a,w=validate_frames(v,w);rm=json.loads(canonical(rm));key=digest(canonical(rm))
                if key in new:raise ValueError('duplicate trajectory')
                links=[]
                for i,n in enumerate(w):
                    if not n:continue
                    raw=a[i].tobytes();h=digest(raw)
                    if h in blocks and blocks[h]!=raw:raise ValueError('digest collision')
                    blocks[h]=raw;refs[h]+=1;links.append(h)
                new[key]=dict(meta=rm,winners=w.tolist(),links=links,dense=digest(a.tobytes()))
            if not new:raise ValueError('empty source revision')
            # Remove former links only after new staging succeeded.
            if old and old['active']:
                for t in old['records'].values():
                    for h in t['links']:
                        refs[h]-=1
                        if refs[h]==0:del refs[h];del blocks[h]
            sources=self._sources.copy();sources[source]=dict(revision=revision,active=True,meta=sm,records=new)
            return self._publish(sources,blocks,refs,source)
    def revoke(self,source,revision,*,expected_root):
        with self._lock:
            self._require(expected_root)
            old=self._sources.get(source)
            if old is None or not old['active'] or old['revision']!=revision:raise ValueError('stale or absent source')
            blocks=self._blocks.copy();refs=self._refs.copy()
            for t in old['records'].values():
                for h in t['links']:
                    refs[h]-=1
                    if refs[h]==0:del refs[h];del blocks[h]
            sources=self._sources.copy()
            sources[source]=dict(revision=revision,active=False,meta_digest=digest(canonical(old['meta'])),records={})
            return self._publish(sources,blocks,refs,source)
    def transact(self,operations,*,expected_root):
        """Atomic distinct-source replacement/revocation batch.

        Operations are tuples:
        ('replace', source, next_revision, source_meta, records)
        ('revoke', source, current_revision)
        One operation per source, one copy of indexes, publish only after all
        staging and commitment succeed. Not a durable journal.
        """
        with self._lock:
            self._require(expected_root)
            if not isinstance(operations,(list,tuple)) or not 1<=len(operations)<=4096:raise ValueError('bounded batch')
            seen=set();sources=self._sources.copy();blocks=self._blocks.copy();refs=self._refs.copy()
            for op in operations:
                if not isinstance(op,tuple) or len(op) not in (3,5) or op[0] not in ('replace','revoke'):raise ValueError('operation format')
                kind,source,revision=op[:3]
                if not isinstance(source,str) or not source or source in seen or type(revision) is not int or revision<0:raise ValueError('distinct source revision')
                seen.add(source);old=sources.get(source)
                if kind=='revoke':
                    if len(op)!=3 or old is None or not old['active'] or old['revision']!=revision:raise ValueError('stale or absent source')
                    next_source=dict(revision=revision,active=False,meta_digest=digest(canonical(old['meta'])),records={})
                else:
                    if len(op)!=5:raise ValueError('replace format')
                    meta,records=op[3:]
                    expected=0 if old is None else old['revision']+1
                    if revision!=expected or not isinstance(meta,dict) or not meta.get('pins'):raise ValueError('source evidence/revision')
                    sm=json.loads(canonical(meta));new={}
                    for rm,v,w in records:
                        a,w=validate_frames(v,w);rm=json.loads(canonical(rm));k=digest(canonical(rm))
                        if k in new:raise ValueError('duplicate trajectory')
                        links=[]
                        for i,count in enumerate(w):
                            if not count:continue
                            raw=a[i].tobytes();h=digest(raw)
                            if h in blocks and blocks[h]!=raw:raise ValueError('digest collision')
                            blocks[h]=raw;refs[h]+=1;links.append(h)
                        new[k]=dict(meta=rm,winners=w.tolist(),links=links,dense=digest(a.tobytes()))
                    if not new:raise ValueError('empty source revision')
                    next_source=dict(revision=revision,active=True,meta=sm,records=new)
                if old and old['active']:
                    for t in old['records'].values():
                        for h in t['links']:
                            refs[h]-=1
                            if refs[h]==0:del refs[h];del blocks[h]
                sources[source]=next_source
            if self.commitment=='patricia-v1':
                from ..y277.trie import put,tree_root
                from ..y278.multi import update_existing
                existing={s:sources[s] for s in seen if s in self._sources}
                tree,_=update_existing(self._tree,existing)
                for s in sorted(seen-self._sources.keys()):tree,_=put(tree,s,sources[s])
                root=tree_root(tree,self.owner,self.encoder)
            else:
                tree=None;root=self._seal(sources)
            self._sources,self._blocks,self._refs,self._root,self._tree=sources,blocks,refs,root,tree
            return root
    def read(self,source,revision,record_meta,*,expected_root,expected_meta):
        with self._lock:
            self._require(expected_root);s=self._sources.get(source)
            if s is None or not s['active'] or s['revision']!=revision or canonical(s['meta'])!=canonical(expected_meta):raise ValueError('source lineage mismatch')
            t=s['records'].get(digest(canonical(record_meta)))
            if t is None or canonical(t['meta'])!=canonical(record_meta):raise ValueError('trajectory mismatch')
            w=np.asarray(t['winners'],dtype='u1');a=np.zeros((len(w),256),dtype='<f4');indices=np.flatnonzero(w)
            if len(indices)!=len(t['links']):raise ValueError('invalid link count')
            for i,h in zip(indices,t['links'],strict=True):
                raw=self._blocks[h]
                if digest(raw)!=h:raise ValueError('corrupt frame block')
                a[i]=np.frombuffer(raw,dtype='<f4')
            if digest(a.tobytes())!=t['dense']:raise ValueError('invalid reconstructed trajectory')
            return a,w
    def counts(self):
        with self._lock:return dict(sources=sum(s['active'] for s in self._sources.values()),blocks=len(self._blocks),references=sum(self._refs.values()),tombstones=sum(not s['active'] for s in self._sources.values()))
    def serialize(self,version=2):
        """Compact bank snapshot; sorted block order; logical manifests use indices."""
        with self._lock:
            if version==1:keys=sorted(self._blocks)
            elif version==2:
                # Logical first-use order retains event/source locality. Block
                # SHA values are already committed in the external logical root.
                keys=list(dict.fromkeys(h for source,s in sorted(self._sources.items())
                         for t in sorted(s['records'].values(),key=lambda x:canonical(x['meta']))
                         for h in t['links']))
                if set(keys)!=set(self._blocks):raise ValueError('unreferenced block')
            else:raise ValueError('snapshot version')
            idx={h:i for i,h in enumerate(keys)}
            sources=json.loads(canonical(self._sources))
            for s in sources.values():
                for t in s['records'].values():t['links']=[idx[h] for h in t['links']]
            md=dict(owner=self.owner,encoder=self.encoder,root=self._root,sources=sources)
            if self.commitment!='flat-v1':md['commitment']=self.commitment
            manifest=canonical(md)
            if len(manifest)>MAX_MANIFEST:raise ValueError('manifest envelope')
            b=(MAGIC if version==1 else MAGIC2)+struct.pack('<II',len(manifest),len(keys))+manifest+b''.join((bytes.fromhex(h) if version==1 else b'')+self._blocks[h] for h in keys)
            return b+sha256(b).digest()
    @classmethod
    def load(cls,blob,*,expected_owner,expected_encoder,expected_root):
        if not isinstance(blob,bytes) or not blob.startswith((MAGIC,MAGIC2)) or len(blob)<len(MAGIC)+8+32 or sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('corrupt snapshot')
        version=1 if blob.startswith(MAGIC) else 2
        pos=len(MAGIC);m,n=struct.unpack_from('<II',blob,pos);pos+=8
        if m>MAX_MANIFEST or len(blob)!=pos+m+(1056 if version==1 else 1024)*n+32:raise ValueError('snapshot length')
        manifest=json.loads(blob[pos:pos+m]);pos+=m
        if (manifest['owner'],manifest['encoder'],manifest['root'])!=(expected_owner,expected_encoder,expected_root):raise ValueError('stale snapshot')
        bank=cls(expected_owner,expected_encoder,commitment=manifest.get('commitment','flat-v1'));keys=[]
        for i in range(n):
            if version==1:
                h=blob[pos:pos+32].hex();raw=blob[pos+32:pos+1056];pos+=1056
                if digest(raw)!=h or (keys and h<=keys[-1]):raise ValueError('invalid block digest/order')
            else:
                raw=blob[pos:pos+1024];pos+=1024;h=digest(raw)
            if h in bank._blocks:raise ValueError('duplicate block')
            if not np.isfinite(np.frombuffer(raw,dtype='<f4')).all():raise ValueError('nonfinite block')
            keys.append(h);bank._blocks[h]=raw
        sources=manifest['sources'];refs=Counter()
        for source,s in sources.items():
            if not isinstance(source,str) or not source or not isinstance(s['revision'],int) or s['revision']<0 or type(s['active']) is not bool:raise ValueError('invalid source')
            if not s['active']:
                if s['records']:raise ValueError('tombstone with records')
                continue
            if not s['meta'].get('pins') or not s['records']:raise ValueError('source evidence')
            for key,t in s['records'].items():
                if key!=digest(canonical(t['meta'])) or not 1<=len(t['winners'])<=MAX_FRAMES or any(type(w) is not int or not 0<=w<=128 for w in t['winners']):raise ValueError('bad trajectory')
                if len(t['links'])!=sum(w>0 for w in t['winners']) or any(type(i) is not int or not 0<=i<n for i in t['links']):raise ValueError('bad frame links')
                t['links']=[keys[i] for i in t['links']];refs.update(t['links'])
        if set(refs)!=set(keys) or bank._seal(sources)!=expected_root:raise ValueError('invalid source manifest')
        if version==2:
            first=list(dict.fromkeys(h for source,s in sorted(sources.items()) for t in sorted(s['records'].values(),key=lambda x:canonical(x['meta'])) for h in t['links']))
            if first!=keys:raise ValueError('invalid first-use order')
        bank._sources=sources;bank._refs=refs;bank._root=expected_root
        if bank.commitment=='patricia-v1':
            from ..y277.trie import put,tree_root
            for source,s in sources.items():bank._tree,_=put(bank._tree,source,s)
            if tree_root(bank._tree,expected_owner,expected_encoder)!=expected_root:raise ValueError('invalid reconstructed Patricia root')
        return bank

"""Per-attempt durable append-only journal for isolated source-qualified experiments.
Never infers engine state from a checkpoint. Explicit provenance and idempotent retry.
"""
from __future__ import annotations
import hashlib,json,os,tempfile
from pathlib import Path

def digest(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def atomic_file(path,data):
    p=Path(path);fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        # Single writer assumption; refuse replacement of an existing record.
        os.link(tmp,p);dirfd=os.open(p.parent,os.O_RDONLY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
    finally:os.unlink(tmp)

class Journal:
    def __init__(self,root,manifest,planned_keys):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.keys=[tuple(k) if type(k) in (tuple,list) else () for k in planned_keys]
        if not self.keys or len(set(self.keys))!=len(self.keys) or any(not k or any(type(x) is not str or not x for x in k) for k in self.keys):raise ValueError('unique typed planned keys')
        if type(manifest) is not dict or set(manifest)!={'owner','runtime_sha256','protocol','provenance'} or manifest['provenance'] not in ('native_execution','archived_replay') or any(type(v) is not str or not v for v in manifest.values()):raise ValueError('explicit owner/protocol/provenance')
        if len(manifest['runtime_sha256'])!=64 or any(x not in '0123456789abcdef' for x in manifest['runtime_sha256']):raise ValueError('runtime sha')
        self.manifest=dict(manifest=dict(manifest),planned_keys=[list(k) for k in self.keys]);raw=canon(self.manifest);self.genesis=digest(raw);p=self.root/'manifest.json'
        if not p.exists():atomic_file(p,raw)
        if p.read_bytes()!=raw:raise ValueError('owner or protocol drift')
        self.records=[];self.prev=self.genesis
        paths=sorted(self.root.glob('record-*.json'))
        for i,p in enumerate(paths):
            if p.name!=f'record-{i:08d}.json' or i>=len(self.keys):raise ValueError('noncontiguous journal')
            d=json.loads(p.read_bytes());self._verify(d,i);self.records.append(d);self.prev=d['chain']
    def _verify(self,d,i):
        if type(d) is not dict or set(d)!={'ordinal','key','previous','record','chain'} or type(d['ordinal']) is not int or d['ordinal']!=i or tuple(d['key'])!=self.keys[i] or d['previous']!=self.prev:raise ValueError('journal order or chain')
        unsigned={k:v for k,v in d.items() if k!='chain'}
        if digest(canon(unsigned))!=d['chain']:raise ValueError('journal record integrity')
        self._validate_record(d['record'])
    def _validate_record(self,r):
        if type(r) is not dict or set(r)!={'snapshot','physical_ticks','start_clock','end_clock','payload'} or type(r['snapshot']) is not str or r['snapshot']!=self.manifest['manifest']['owner']:raise ValueError('snapshot or payload identity')
        ticks=r['physical_ticks'];start=r['start_clock'];end=r['end_clock']
        if any(type(x) is not int for x in (ticks,start,end)) or ticks<=0 or start<0 or end-start!=ticks:raise ValueError('actual tick accounting')
        if type(r['payload']) is not dict:raise ValueError('typed payload')
    def append(self,key,record):
        if type(key) not in (tuple,list):raise ValueError('typed attempt key')
        k=tuple(key);self._validate_record(record);record=json.loads(canon(record));i=len(self.records)
        if k in self.keys[:i]:
            old=self.records[self.keys.index(k)]
            if canon(old['record'])!=canon(record):raise ValueError('conflicting retry')
            return False
        if i>=len(self.keys) or k!=self.keys[i]:raise ValueError('unexpected next attempt')
        unsigned=dict(ordinal=i,key=list(k),previous=self.prev,record=record);d=dict(unsigned,chain=digest(canon(unsigned)))
        atomic_file(self.root/f'record-{i:08d}.json',canon(d));self._verify(d,i);self.records.append(d);self.prev=d['chain'];return True
    def summary(self):
        observed=sum(x['record']['physical_ticks'] for x in self.records);prov=self.manifest['manifest']['provenance']
        return dict(provenance=prov,observed_receipt_ticks=observed,new_physical_ticks=observed if prov=='native_execution' else 0,committed=len(self.records),planned=len(self.keys),complete=len(self.records)==len(self.keys),head=self.prev)

"""Private, bounded detached Hippocampus+DHT atomic retention candidate."""
import copy
import dataclasses
import hashlib
import json
import weakref
from contextlib import contextmanager

import torch

from native_dht_window import require
from transactional_retention import TransactionalRetention, exec_id, full_pin, canonical_value
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus

REPLAY = ('episodes', '_episode_keys', '_episode_keys_owner_id', 'episode_epochs')
META = ('groups', 'receipts', 'counters', 'epoch', 'pin')

def tensor_record(x):
    require(type(x) is torch.Tensor and x.device.type == 'cpu' and x.layout == torch.strided,
            'bounded detached CPU dense tensor')
    a = x.detach().contiguous().view(torch.uint8).numpy()
    return ('tensor', str(x.dtype), tuple(x.shape), tuple(x.stride()), x.storage_offset(),
            hashlib.sha256(a.tobytes()).hexdigest())

def typed(x):
    if type(x) is torch.Tensor:
        return tensor_record(x)
    if type(x) is torch.Generator:
        return ('generator', str(x.device), tensor_record(x.get_state()))
    if type(x) is HippocampusCfg:
        return ('cfg', typed(vars(x)))
    if type(x) is dict:
        return ('dict', tuple((typed(k), typed(v)) for k,v in x.items()))
    if type(x) in (tuple,list):
        return (type(x).__name__, tuple(typed(v) for v in x))
    if type(x) is set:
        return ('set', tuple(sorted((typed(v) for v in x), key=repr)))
    if type(x) is bool:
        return ('bool', x)
    return canonical_value(x)

def seal(x):
    return hashlib.sha256(json.dumps(typed(x),ensure_ascii=True,separators=(',',':')).encode()).hexdigest()

def outer_fields(h):
    return {k:v for k,v in vars(h).items() if k not in REPLAY and k != 'vsa_dht'}

def neural_pin(h):
    o=outer_fields(h)
    aliases=tuple((a,b) for i,a in enumerate(o) for b in list(o)[i+1:] if o[a] is o[b]
                  and isinstance(o[a],(torch.Tensor,torch.Generator,HippocampusCfg)))
    storage_aliases=tuple((a,b) for i,a in enumerate(o) for b in list(o)[i+1:]
                          if type(o[a])is torch.Tensor and type(o[b])is torch.Tensor
                          and o[a].untyped_storage().data_ptr()==o[b].untyped_storage().data_ptr())
    return seal((o, aliases, storage_aliases))

def replay_pin(h):
    return seal((h.episodes,h._episode_keys,h.episode_epochs,h._episode_keys_owner_id==id(h.episodes)))

def validate_replay(h):
    require(len(h.episodes)==len(h.episode_epochs)<=h.max_episodes
            and all(type(e)is int and e>=0 for e in h.episode_epochs),'exact replay epochs')
    keys=[]; links=[]; candidates=[]
    for i,ep in enumerate(h.episodes):
        if len(ep)>5 and isinstance(ep[5],dict):
            p=ep[5];keys.append(p['key'])
            if 'dht_episode_id' in p:
                eid=p['dht_episode_id']
                require(type(eid)is int and eid in h.vsa_dht.episodes_vsa,'current payload DHT link')
                links.append(eid);candidates.append((i,ep,eid))
    require(len(keys)==len(set(keys)) and set(keys)==h._episode_keys
            and h._episode_keys_owner_id==id(h.episodes),'exact current replay key set')
    addresses=h.check_language_owner_addresses(candidates)
    require(len(links)==len(set(links)) and set(addresses)=={i for i,_,_ in candidates} and all(addresses.values()),
            'actual native current linked address')
    return len(links)

def strict_fork(p,new_owner):
    p._scope_identity()
    q=copy.copy(p);q.owner=new_owner;q._owner_ref=weakref.ref(new_owner);q.busy=False
    q.groups=dict(p.groups);q.receipts=dict(p.receipts);q.counters=dict(p.counters)
    q._check();return q

class _Refused(Exception): pass

class _DHTWrite:
    def __init__(self,q,permit,inject):
        self.q=q;self.permit=permit;self.inject=inject;self.writes=0
    def __getattr__(self,key):
        return getattr(self.q.owner,key)
    def store_composite_episode(self,slot_codes,salience,ca1_mismatch,concepts):
        require(self.writes==0,'one actual native DHT write per outer episode')
        self.writes+=1
        eid=self.q.store(slot_codes,salience,self.permit,
                         native_metadata=(ca1_mismatch,concepts))
        if eid is None:raise _Refused()
        require(self.inject!='after_dht','injected after actual detached DHT write')
        return eid

class OuterHippocampusRetention:
    def __init__(self,h,qualifier,recent=1,unqualified_cap=1):
        require(type(h)is Hippocampus and type(h.cfg)is HippocampusCfg
                and 1<=h.cfg.n_ec<=128 and 1<=h.cfg.n_dg<=256 and 1<=h.cfg.n_ca3<=128
                and 1<=h.max_episodes<=512 and not h.episodes,
                'fresh bounded detached exact outer component')
        self.h=h;self._href=weakref.ref(h);self.execution=exec_id()
        self.p=self._new_policy(h.vsa_dht,qualifier,recent,unqualified_cap)
        self._p=self.p;self.busy=False;self.closed=False;self.broken=False
        self.npin=neural_pin(h);self.rpin=replay_pin(h);validate_replay(h)

    def _new_policy(self,dht,qualifier,recent,cap):
        return TransactionalRetention(dht,qualifier,recent,cap)

    def _outer_stage(self,h):
        return copy.deepcopy(h)

    def _identity(self):
        require(self.execution==exec_id() and self.h is self._href() and self.p is self._p
                and self.h.vsa_dht is self.p.owner,'exclusive original outer/source owner')
        self.p._scope_identity()

    def _check(self):
        require(not self.closed and not self.busy and not self.broken,'inactive exact outer owner')
        self._identity();self.p._check()
        try:
            require(neural_pin(self.h)==self.npin and replay_pin(self.h)==self.rpin,
                    'stale native outer state')
        except BaseException:
            self.broken=True;raise

    @contextmanager
    def _scope(self):
        self._check();self.busy=True
        try:yield
        finally:self.busy=False

    def verify(self):
        with self._scope():
            return dict(neural=self.npin,replay=self.rpin,links=validate_replay(self.h),
                        policy=self.p.verify())

    def store(self,*args,permit,inject=None,**kwargs):
        require(inject in (None,'after_dht','before_commit','after_dht_swap','after_replay_swap','after_policy_swap'),
                'fixed outer publication failure point')
        with self._scope():
            h=self.h;p=self.p
            require(permit is None or p.qualifier.current(permit),'explicit current source permit')
            root_dict=h.vsa_dht.__dict__
            root_fields=tuple(getattr(h,k) for k in REPLAY)
            root_meta=tuple(getattr(p,k) for k in META)
            stage=self._outer_stage(h)
            # Deepcopy changes object IDs; keep exact active owner relation, not stale ID value.
            stage._episode_keys_owner_id=id(stage.episodes)
            require(neural_pin(stage)==self.npin and replay_pin(stage)==self.rpin,
                    'exact detached outer stage')
            q=strict_fork(p,stage.vsa_dht);facade=_DHTWrite(q,permit,inject)
            stage.vsa_dht=facade
            try:
                accepted=stage.store_episode(*args,**kwargs)
            except _Refused:
                return False
            finally:
                stage.vsa_dht=q.owner
            if not accepted:
                require(facade.writes==0,'native duplicate without DHT mutation')
                return False
            require(facade.writes==1,'one actual native DHT store')
            # Only addresses actually absent after this admitted DHT write are unlinked.
            # Historical replay and language payload are otherwise unchanged.
            for ep in stage.episodes:
                if len(ep)>5 and isinstance(ep[5],dict):
                    pl=ep[5]
                    if 'dht_episode_id' in pl and pl['dht_episode_id'] not in q.owner.episodes_vsa:
                        del pl['dht_episode_id']
            validate_replay(stage);q.verify()
            require(neural_pin(stage)==self.npin,'actual store did not change neural/RNG state')
            new_replay=replay_pin(stage)
            self._identity()
            require(neural_pin(h)==self.npin and replay_pin(h)==self.rpin and p._fingerprint(h.vsa_dht)==p.pin
                    and h.vsa_dht.__dict__ is root_dict and p._all_current(q.receipts),
                    'source and original actual outer state still current')
            require(inject!='before_commit','injected before outer publication')
            try:
                h.vsa_dht.__dict__=q.owner.__dict__
                require(inject!='after_dht_swap','injected after outer DHT publication')
                for k in REPLAY:setattr(h,k,getattr(stage,k))
                require(inject!='after_replay_swap','injected after outer replay publication')
                for k in META:setattr(p,k,getattr(q,k))
                require(inject!='after_policy_swap','injected after outer policy publication')
                require(neural_pin(h)==self.npin and replay_pin(h)==new_replay
                        and p._fingerprint(h.vsa_dht)==q.pin,'exact outer commit')
                validate_replay(h)
            except BaseException:
                h.vsa_dht.__dict__=root_dict
                for k,v in zip(REPLAY,root_fields):setattr(h,k,v)
                for k,v in zip(META,root_meta):setattr(p,k,v)
                require(neural_pin(h)==self.npin and replay_pin(h)==self.rpin
                        and p._fingerprint(h.vsa_dht)==p.pin,'exact outer rollback')
                raise
            self.rpin=new_replay
            return True

    def close(self):
        require(self.execution==exec_id() and not self.busy,'exclusive outer close')
        self.p.close();self.closed=True

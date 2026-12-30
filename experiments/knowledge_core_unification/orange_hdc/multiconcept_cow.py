"""Actual native multiple concept metadata COW, detached bounded outer owner."""
import copy
from types import MappingProxyType
from binary_cow_retention import BinaryCowRetention
from cow_retention import check_native
from transactional_retention import FIELDS,require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from outer_hippo_retention import OuterHippocampusRetention

def stage_explicit_cow(h,codes,evict,concepts):
    check_native()
    require(type(h)is SBCVSAShardedHippocampus and set(vars(h))==FIELDS
            and (evict is None or evict in h.episodes_vsa),'exact detached native staging owner')
    conceptset=set(concepts or ())
    s=object.__new__(type(h));s.__dict__=dict(vars(h));track=[]
    def protect(d,k,v,q):
        d[k]=q;track.append((d,k,q,v))
    s.role_codes=tuple(h.role_codes);s.shard_counts=list(h.shard_counts)
    s.episodes_vsa=dict(h.episodes_vsa);s.episode_slot_codes=dict(h.episode_slot_codes)
    affected=set();buckets=[]
    for i,sh in enumerate(h.shard_buckets):
        c=codes[i%len(codes)];b=h._lsh_bucket(c);b2=(c[4]*131+c[5]*37+c[6]*7+c[7])%h.n_lsh_buckets
        affected.update(x[0]for x in sh.get(b,())[-9:])
        d={}
        for k,v in sh.items():
            if k in(b,b2):d[k]=list(v)
            else:protect(d,k,v,tuple(v))
        buckets.append(d)
    s.shard_buckets=buckets
    if h._last_stored_ep_id is not None:affected.add(h._last_stored_ep_id)
    for c in conceptset:affected.update(h.concept_to_episodes.get(c,())[-9:])
    # All endpoints of native bind_concept_edge last4 pairs are included.
    source_touched=set(affected);incoming_touched=set(affected)
    if evict is not None:
        source_touched.update(h._ppr_incoming.get(evict,set())if h._ppr_incoming is not None else (k for k,v in h.ppr_adj.items()if evict in v))
        incoming_touched.update(h.ppr_adj.get(evict,{}))
    d={}
    for k,v in h.ppr_adj.items():
        if k in source_touched:d[k]=dict(v)
        else:protect(d,k,v,MappingProxyType(v))
    s.ppr_adj=d
    if h._ppr_incoming is not None:
        d={}
        for k,v in h._ppr_incoming.items():
            if k in incoming_touched:d[k]=set(v)
            else:protect(d,k,v,frozenset(v))
        s._ppr_incoming=d
    d={}
    for k,v in h.concept_to_episodes.items():
        if k in conceptset:d[k]=list(v)
        else:protect(d,k,v,tuple(v))
    s.concept_to_episodes=d;d={}
    for k,v in h.episode_to_concepts.items():protect(d,k,v,tuple(v))
    s.episode_to_concepts=d;d={}
    # Native bind_concept_edge mutates directed maps for supplied concepts only.
    for k,v in h.concept_adj.items():
        if k in conceptset:d[k]=dict(v)
        else:protect(d,k,v,MappingProxyType(v))
    s.concept_adj=d
    def finalize():
        for d,k,q,v in track:
            if d.get(k)is q:d[k]=v
        s.role_codes=h.role_codes
    return s,finalize

class MultiConceptBinaryCow(BinaryCowRetention):
    def _supports_native_metadata(self):return type(self)is MultiConceptBinaryCow
    def _stage_explicit(self,h,codes,evict,concepts):return stage_explicit_cow(h,codes,evict,concepts)

class OuterMultiConceptCow(OuterHippocampusRetention):
    def _new_policy(self,dht,qualifier,recent,cap):return MultiConceptBinaryCow(dht,qualifier,recent,cap)
    def _outer_stage(self,h):
        # The shadow itself is read-only except for the root swap of its
        # exact inner guarded COW transaction; no native store runs on it.
        shadow=object.__new__(type(h.vsa_dht));shadow.__dict__=dict(vars(h.vsa_dht))
        return copy.deepcopy(h,{id(h.vsa_dht):shadow})

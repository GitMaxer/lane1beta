"""V.16: atomic append-only version revisions on a disposable native DHT owner.

This is opt-in research, not a live checkpoint mutation or a factual truth
oracle. World and knowledge clocks, directed key and supersession are
explicit externally attested metadata. Only native store_episode owns
payload/address creation. Preserve historical residents; refuse capacity
pressure rather than silently deleting a protected version.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import random
import numpy as np
import torch
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from .memory import EpisodeVersion, VersionLedger
from .versioned_routes import NativeVersionBinding, NativeVersionRoute, capture_native_version_binding


@dataclass(frozen=True)
class NativeRevisionJournal:
    versions: tuple[EpisodeVersion,...] = ()
    bindings: tuple[NativeVersionBinding,...] = ()

    def __post_init__(self):
        if (type(self.versions) is not tuple or type(self.bindings) is not tuple
                or len(self.versions)!=len(self.bindings)
                or any(type(r) is not EpisodeVersion for r in self.versions)
                or any(type(b) is not NativeVersionBinding for b in self.bindings)):
            raise ValueError('invalid revision journal')
        if self.versions:
            # Reuse canonical native manifest validation, including lineage.
            NativeVersionRoute(self.versions,self.bindings,self.versions[0].semantic_key,0,0)

    def state_dict(self):
        return {'schema':'ziwago.research.native_revision_journal.v1',
                'versions':[{**asdict(r),'semantic_key':list(r.semantic_key)} for r in self.versions],
                'bindings':[asdict(b) for b in self.bindings]}

    def sha256(self):
        return data_sha256(self.state_dict())

    @classmethod
    def from_state_dict(cls,state,*,expected_sha256):
        if (not isinstance(state,dict) or set(state)!={'schema','versions','bindings'}
                or state['schema']!='ziwago.research.native_revision_journal.v1'
                or type(state['versions']) is not list or type(state['bindings']) is not list
                or data_sha256(state)!=expected_sha256):
            raise ValueError('invalid or unpinned revision journal')
        try:
            obj=cls(tuple(EpisodeVersion(**{**r,'semantic_key':tuple(r['semantic_key'])}) for r in state['versions']),
                    tuple(NativeVersionBinding(**r) for r in state['bindings']))
        except (TypeError,KeyError) as exc:raise ValueError('invalid revision journal rows') from exc
        if obj.sha256()!=expected_sha256:raise ValueError('noncanonical revision journal')
        return obj

    def route(self,key,*,valid_at,known_at):
        return NativeVersionRoute(self.versions,self.bindings,key,valid_at,known_at)

    def validate_owner(self,owner):
        for row,binding in zip(self.versions,self.bindings,strict=True):
            if capture_native_version_binding(owner.episodic,row)!=binding:
                raise ValueError('stale or changed native revision owner')


def owner_sha256(owner):
    return data_sha256(export_runtime_tree(owner))


def _old_native_addresses(h,ids):
    d=h.vsa_dht
    return data_sha256(export_runtime_tree([(i,d.episodes_vsa[i],d.episode_slot_codes[i]) for i in sorted(ids)]))


def _rng_equal(a,b):
    return a[0]==b[0] and np.array_equal(a[1],b[1]) and a[2:]==b[2:]


@torch.no_grad()
def append_native_revision(owner,journal,*,expected_journal_sha256,expected_owner_sha256,
                           semantic_key,version_id,valid_from,valid_to,recorded_at,supersedes,
                           ec,dg,ca3,context,language_payload,chronology,error=.1,uncertainty=.1):
    """All-or-nothing resident version append; never write a native matrix.

    The isolated CPU adapter is deliberately bounded. A matched precondition
    requires exact logical owner and journal digests; no concurrent writers
    are supported. If any native write, link validation or retention check
    fails, restore owner state and global RNG and raise. Journal is immutable
    and returned only after commit. No automatic release or CA3 weight edit.
    """
    if type(owner) is not DualHippocampus or type(journal) is not NativeRevisionJournal:
        raise ValueError('explicit isolated DualHippocampus and journal required')
    h=owner.episodic;d=h.vsa_dht
    if (h.w_ca3.device.type!='cpu' or h.cfg.n_ca3>256 or h.cfg.n_dg>512 or h.cfg.n_ec>128
            or len(h.episodes)>256 or len(d.episodes_vsa)>256):
        raise ValueError('research receiver outside bounded CPU envelope')
    snapshot=export_runtime_tree(owner);before=data_sha256(snapshot)
    if before!=expected_owner_sha256 or journal.sha256()!=expected_journal_sha256:
        raise ValueError('stale transaction precondition')
    journal.validate_owner(owner)
    if len(h.episodes)>=h.max_episodes or len(d.episodes_vsa)>=d.shard_capacity:
        raise ValueError('version admission would pressure historical capacity')
    if not isinstance(chronology,dict) or not isinstance(chronology.get('source_sha256'),str):
        raise ValueError('source chronology required')
    provisional=EpisodeVersion(semantic_key,version_id,'pending',chronology['source_sha256'],valid_from,valid_to,recorded_at,supersedes)
    ledger=VersionLedger()
    for r in journal.versions:ledger.append(r)
    ledger.append(provisional)  # fail invalid supersession before native write
    n=len(h.episodes);ids=set(d.episodes_vsa)
    old_episode_sha=data_sha256(export_runtime_tree(h.episodes));old_addr=_old_native_addresses(h,ids)
    old_epochs=tuple(h.episode_epochs);old_weights=data_sha256([h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq])
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
    try:
        if owner.store_episode(ec,dg,ca3,error,uncertainty,context=context,
                               language_payload=language_payload,chronology=chronology) is not True:
            raise ValueError('native observation was duplicate or declined')
        if len(h.episodes)!=n+1 or len(d.episodes_vsa)!=len(ids)+1 or not ids<=set(d.episodes_vsa):
            raise RuntimeError('native append lost or replaced resident episode')
        if (data_sha256(export_runtime_tree(h.episodes[:n]))!=old_episode_sha
                or _old_native_addresses(h,ids)!=old_addr or tuple(h.episode_epochs[:n])!=old_epochs
                or data_sha256([h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq])!=old_weights):
            raise RuntimeError('native append mutated protected history or CA3 weights')
        payload=h.episodes[-1][5];eid=payload.get('dht_episode_id')
        if type(eid) is not int or set(d.episodes_vsa)-ids!={eid}:
            raise RuntimeError('new native episode identity not unique')
        row=EpisodeVersion(semantic_key,version_id,str(eid),chronology['source_sha256'],valid_from,valid_to,recorded_at,supersedes)
        binding=capture_native_version_binding(h,row)
        result=NativeRevisionJournal(journal.versions+(row,),journal.bindings+(binding,))
        result.validate_owner(owner)
        after=owner_sha256(owner)
        if not (random.getstate()==rng[0] and _rng_equal(np.random.get_state(),rng[1]) and torch.equal(torch.get_rng_state(),rng[2])):
            raise RuntimeError('unexpected global RNG mutation during native append')
    except BaseException:
        restored=load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        if restored is not owner or owner_sha256(owner)!=before:
            raise RuntimeError('native revision failed full owner rollback')
        raise
    return result,dict(version_id=version_id,native_episode_id=eid,owner_before_sha256=before,owner_after_sha256=after,
                       journal_before_sha256=expected_journal_sha256,journal_after_sha256=result.sha256(),
                       protected_residents=n,protected_addresses=len(ids),ca3_weights_unchanged=True,
                       native_append_performed=True,release_permitted=False)

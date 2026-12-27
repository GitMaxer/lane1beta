"""Attested version filtering on existing native DHT recall only.

This research sidecar does not infer a fact key, role, time, source precedence
or answer. Caller supplies an independently attested world/knowledge-time
query. A native episode must have unique live ownership, all four stored
address receipts and exact content identity. The route can *remove* recalled
episodes, never inject a missed candidate, answer, token score or state write.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import re

from .memory import EpisodeVersion, VersionLedger
from ziwago.memory.hippocampus import (
    _episode_chronology, _chronology_key, _chronology_conflicts,
    valid_language_replay_payload,
)
from ziwago.organism.trainer_handoff import data_sha256


_SHA=re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class NativeVersionBinding:
    version_id: str
    native_episode_id: int
    owner_sha256: str
    source_sha256: str
    trajectory_id: str
    observed_step: int
    observed_tick: int

    def __post_init__(self):
        if (not isinstance(self.version_id,str) or not self.version_id
                or type(self.native_episode_id) is not int or self.native_episode_id<0
                or not isinstance(self.owner_sha256,str) or not _SHA.fullmatch(self.owner_sha256)
                or not isinstance(self.source_sha256,str) or not _SHA.fullmatch(self.source_sha256)
                or not isinstance(self.trajectory_id,str) or not self.trajectory_id
                or type(self.observed_step) is not int or self.observed_step<0
                or type(self.observed_tick) is not int or self.observed_tick<0):
            raise ValueError('invalid native version binding')


def _native_owner(hippocampus,eid):
    """Check current unique resident owner, no fallback to buffer index."""
    dht=hippocampus.vsa_dht
    if eid not in dht.episodes_vsa:
        raise ValueError('missing live DHT address')
    matches=[]
    for idx,episode in enumerate(hippocampus.episodes):
        if len(episode)<=5 or not isinstance(episode[5],dict): continue
        raw=episode[5].get('dht_episode_id')
        # Count decimal legacy aliases as contested ownership, never admit.
        try:
            claim=raw if type(raw) is int else int(raw) if isinstance(raw,str) else None
        except ValueError:
            claim=None
        if claim==eid: matches.append((idx,episode))
    if len(matches)!=1 or type(matches[0][1][5]['dht_episode_id']) is not int:
        raise ValueError('missing or contested native episode owner')
    idx,episode=matches[0]
    payload=episode[5]
    if not valid_language_replay_payload(payload):
        raise ValueError('invalid native replay payload')
    if payload.get('query_context') is None or eid not in dht.episode_slot_codes:
        raise ValueError('missing complete native address receipt')
    if not hippocampus.check_language_owner_addresses([(idx,episode,eid)]).get(idx,False):
        raise ValueError('inconsistent native DHT owner address')
    chronology=_episode_chronology(episode)
    if chronology is None: raise ValueError('missing observed episode chronology')
    observed=[_episode_chronology(row) for row in hippocampus.episodes]
    key=_chronology_key(chronology)
    if (sum(r is not None and _chronology_key(r)==key for r in observed)!=1
            or key[:2] in _chronology_conflicts(observed)):
        raise ValueError('contested observed episode chronology')
    fingerprint=data_sha256({
        'episode':episode,'native_episode_id':eid,
        'bound':dht.episodes_vsa[eid],'slot_codes':dht.episode_slot_codes[eid],
        'role_codes':dht.role_codes,
    })
    return chronology,fingerprint


def capture_native_version_binding(hippocampus,row):
    """Bind caller metadata to an existing native episode, without writing it."""
    if type(row) is not EpisodeVersion or not row.episode_id.isdecimal():
        raise ValueError('canonical native episode identity required')
    eid=int(row.episode_id)
    if str(eid)!=row.episode_id:
        raise ValueError('noncanonical native episode identity')
    chronology,fingerprint=_native_owner(hippocampus,eid)
    if row.source_id!=chronology['source_sha256']:
        raise ValueError('source does not match observed chronology')
    return NativeVersionBinding(row.version_id,eid,fingerprint,chronology['source_sha256'],
                                chronology['trajectory_id'],chronology['step'],chronology['tick'])


@dataclass(frozen=True)
class NativeVersionRoute:
    """Immutable query scoped by explicit attested bitemporal metadata.

    Physical tick is never treated as subject-world validity time. The
    version source must equal the observed source SHA. This is a research
    metadata attestation, not a signature or semantic truth guarantee.
    """
    versions: tuple[EpisodeVersion,...]
    bindings: tuple[NativeVersionBinding,...]
    semantic_key: tuple[str,str,str]
    valid_at: int
    known_at: int

    def __post_init__(self):
        if (not isinstance(self.versions,tuple) or not self.versions
                or not isinstance(self.bindings,tuple)
                or any(type(r) is not EpisodeVersion for r in self.versions)
                or any(type(b) is not NativeVersionBinding for b in self.bindings)
                or not isinstance(self.semantic_key,tuple) or len(self.semantic_key)!=3
                or any(not isinstance(x,str) or not x for x in self.semantic_key)
                or type(self.valid_at) is not int or type(self.known_at) is not int):
            raise ValueError('invalid native version route')
        ledger=VersionLedger()
        for row in self.versions:
            ledger.append(row)
        binding_map={b.version_id:b for b in self.bindings}
        row_map={r.version_id:r for r in self.versions}
        if (len(binding_map)!=len(self.bindings) or set(binding_map)!=set(row_map)
                or len({b.native_episode_id for b in self.bindings})!=len(self.bindings)):
            raise ValueError('every version requires a distinct explicit native binding')
        for ident,binding in binding_map.items():
            row=row_map[ident]
            if str(binding.native_episode_id)!=row.episode_id or binding.source_sha256!=row.source_id:
                raise ValueError('version binding identity mismatch')

    def state_dict(self):
        """Data-only metadata manifest. No fact value, query vector or logits."""
        versions=[asdict(row) for row in self.versions]
        for row in versions: row["semantic_key"]=list(row["semantic_key"])
        return {"schema":"ziwago.research.native_version_route.v1",
                "versions":versions,"bindings":[asdict(row) for row in self.bindings],
                "semantic_key":list(self.semantic_key),"valid_at":self.valid_at,"known_at":self.known_at}

    def manifest_sha256(self):
        return data_sha256(self.state_dict())

    @classmethod
    def from_state_dict(cls,state,*,expected_sha256):
        """Load a pinned data-only manifest; external digest is an attestation."""
        if (not isinstance(expected_sha256,str) or not _SHA.fullmatch(expected_sha256)
                or not isinstance(state,dict)
                or set(state)!={"schema","versions","bindings","semantic_key","valid_at","known_at"}
                or state["schema"]!="ziwago.research.native_version_route.v1"
                or not isinstance(state["versions"],list)
                or not isinstance(state["bindings"],list)
                or not isinstance(state["semantic_key"],list)):
            raise ValueError("invalid version manifest")
        if data_sha256(state)!=expected_sha256: raise ValueError("version manifest digest mismatch")
        try:
            rows=tuple(EpisodeVersion(**{**row,"semantic_key":tuple(row["semantic_key"])})
                       for row in state["versions"] if isinstance(row,dict) and isinstance(row.get("semantic_key"),list))
            if len(rows)!=len(state["versions"]): raise ValueError("invalid version rows")
            bindings=tuple(NativeVersionBinding(**row) for row in state["bindings"])
        except (TypeError,KeyError) as exc:
            raise ValueError("invalid version manifest rows") from exc
        route=cls(rows,bindings,tuple(state["semantic_key"]),state["valid_at"],state["known_at"])
        if route.manifest_sha256()!=expected_sha256:
            raise ValueError("noncanonical version manifest")
        return route

    def report(self,hippocampus,recalled_ids):
        """Return at most one already-recalled eligible native ID."""
        if (not isinstance(recalled_ids,(tuple,list)) or any(type(i) is not int or i<0 for i in recalled_ids)
                or len(set(recalled_ids))!=len(recalled_ids)):
            raise ValueError('invalid native recall IDs')
        ledger=VersionLedger()
        for row in self.versions: ledger.append(row)
        resolution=ledger.lookup(self.semantic_key,valid_at=self.valid_at,known_at=self.known_at)
        result={'status':resolution['status'],'selected_episode_id':None,
                'version_ids':resolution['version_ids'],'valid_at':self.valid_at,'known_at':self.known_at,
                'native_recalled_count':len(recalled_ids),'injected_episode_ids':(),
                'manifest_sha256':self.manifest_sha256(),
                'execution_permitted':False,'release_permitted':False}
        if resolution['status']!='current': return result
        ident=resolution['version_ids'][0]
        row=next(r for r in self.versions if r.version_id==ident)
        binding=next(b for b in self.bindings if b.version_id==ident)
        try:
            now=capture_native_version_binding(hippocampus,row)
        except (ValueError,TypeError,RuntimeError,IndexError,KeyError,OverflowError):
            result['status']='binding_unavailable'
            return result
        if now!=binding:
            result['status']='binding_changed'
            return result
        if binding.native_episode_id not in recalled_ids:
            result['status']='selected_version_not_recalled'
            return result
        result.update(status='eligible_recalled_version',selected_episode_id=binding.native_episode_id)
        return result


@dataclass(frozen=True)
class ReplayUtilityReceipt:
    """Caller-calibrated value and actual tick cost, pinned to native owner.

    No reward is derived from factual answer labels or nearest-neighbor
    similarity. An attestation is not a proof of calibration.
    """
    binding: NativeVersionBinding
    family: str
    measurement_id: str
    split: str
    need: float
    gain: float
    cost_ticks: int
    novelty: float=0.
    retention_risk: float=0.

    def __post_init__(self):
        from .memory import scalar
        if (type(self.binding) is not NativeVersionBinding
                or not isinstance(self.family,str) or not self.family
                or not isinstance(self.measurement_id,str) or not self.measurement_id
                or self.split!="calibration"
                or type(self.cost_ticks) is not int or self.cost_ticks<1):
            raise ValueError('invalid calibration replay receipt')
        for name in ('need','gain','novelty','retention_risk'):
            scalar(getattr(self,name),name,0)


def preview_versioned_replay(hippocampus,proposals,*,budget_ticks,novelty_weight=0.,risk_weight=0.,family_floor=False):
    """Plan over attested current native recall; do not execute or debit SWR.

    Each proposal is a tuple (route, actual recall IDs, calibration utility).
    A stale utility, mismatched source, unobserved/contested version or absent
    current native recall is rejected. No target IDs or reply text are used.
    """
    from .dynamics import ReplayItem,replay_plan
    if not isinstance(proposals,(list,tuple)): raise ValueError('explicit replay proposals required')
    eligible=[]; rejected=[]; seen=set(); measurements=set(); clocks=None
    for proposal in proposals:
        if not isinstance(proposal,tuple) or len(proposal)!=3:
            raise ValueError('invalid replay proposal')
        route,recall,utility=proposal
        if type(route) is not NativeVersionRoute or type(utility) is not ReplayUtilityReceipt:
            raise ValueError('invalid route or utility receipt')
        if utility.measurement_id in measurements:
            raise ValueError('duplicate calibration measurement')
        measurements.add(utility.measurement_id)
        now=(route.valid_at,route.known_at)
        if clocks is None: clocks=now
        if clocks!=now: raise ValueError('replay scopes must use identical explicit clocks')
        report=route.report(hippocampus,recall)
        if report['status']!='eligible_recalled_version':
            rejected.append({'version_id':utility.binding.version_id,'reason':report['status']})
            continue
        selected=report['selected_episode_id']
        ident=report['version_ids'][0]
        binding=next(b for b in route.bindings if b.version_id==ident)
        if utility.binding!=binding:
            rejected.append({'version_id':utility.binding.version_id,'reason':'stale_or_wrong_utility_binding'})
            continue
        if selected in seen: raise ValueError('duplicate selected native replay owner')
        seen.add(selected)
        eligible.append(ReplayItem(str(selected),utility.family,utility.need,utility.gain,
                                   utility.cost_ticks,utility.novelty,utility.retention_risk,True))
    planned=replay_plan(eligible,budget_ticks,novelty_weight=novelty_weight,
                        risk_weight=risk_weight,family_floor=family_floor)
    return {**planned,'native_episode_ids':tuple(int(i) for i in planned['episode_ids']),
            'rejected':tuple(rejected),'query_clocks':clocks,'release_permitted':False,
            'native_replay_performed':False,'native_debit_performed':False}


def preview_observed_successor(hippocampus,left,right,left_recalled,right_recalled,psi,next_psi,*,alpha,gamma):
    """TD proposal only across verified adjacent observed native episodes.

    Native DHT graph proximity is not chronology. Require both version
    selections to be eligible, same explicit validity/knowledge clocks and
    same caller-attested scope, unique adjacent observed steps and exact
    previous tick. The local feature is native CA3 population bipolarization.
    """
    from collections import Counter
    from .dynamics import successor_step
    from .memory import array
    from ziwago.memory.hippocampus import _provenance_adjacent
    old=array(psi,1,'successor_state')
    if type(left) is not NativeVersionRoute or type(right) is not NativeVersionRoute:
        raise ValueError('explicit route pair required')
    if (left.valid_at,left.known_at,left.semantic_key[2])!=(right.valid_at,right.known_at,right.semantic_key[2]):
        return {'state':old,'status':'different_clock_or_scope','execution_permitted':False}
    a,b=left.report(hippocampus,left_recalled),right.report(hippocampus,right_recalled)
    if a['status']!='eligible_recalled_version' or b['status']!='eligible_recalled_version':
        return {'state':old,'status':'version_route_unavailable','execution_permitted':False}
    def row(eid):
        return next(ep for ep in hippocampus.episodes if len(ep)>5 and isinstance(ep[5],dict)
                    and type(ep[5].get('dht_episode_id')) is int and ep[5]['dht_episode_id']==eid)
    left_ep,right_ep=row(a['selected_episode_id']),row(b['selected_episode_id'])
    left_ch,right_ch=_episode_chronology(left_ep),_episode_chronology(right_ep)
    observed=[r for ep in hippocampus.episodes if (r:=_episode_chronology(ep)) is not None]
    counts=Counter(_chronology_key(r) for r in observed)
    if not _provenance_adjacent(left_ch,right_ch,1,counts,_chronology_conflicts(observed)):
        return {'state':old,'status':'unobserved_adjacency','execution_permitted':False}
    population=left_ep[2]
    if not hippocampus._has_informative_ca3_pattern(population):
        return {'state':old,'status':'uninformative_native_population','execution_permitted':False}
    feature=hippocampus._binarize(population).detach().cpu().double().numpy()
    result=successor_step(old,feature,next_psi,alpha=alpha,gamma=gamma,contiguous=True,same_scope=True)
    return {**result,'source_native_episode_id':a['selected_episode_id'],
            'target_native_episode_id':b['selected_episode_id'],'release_permitted':False,
            'native_graph_write_performed':False}

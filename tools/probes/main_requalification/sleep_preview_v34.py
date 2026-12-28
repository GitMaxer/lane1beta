"""Detached exact native SWR selection preview on pinned public main.

Use existing native preflight and _swr_window with an independent cloned
CPU RNG; no actual replay, writer or sleep clock is run by preview. Only
the V31 bounded current-seeded disposable seam is admitted. No general
production scheduling or new native source guard.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.hippocampus import Hippocampus,_swr_window,valid_language_replay_payload,SWR_ADENOSINE_THRESHOLD,SWR_ACH_MAX
from .memory import VersionLedger
from .versioned_sleep import run_native_sleep_window


@dataclass(frozen=True)
class SelectionReceipt:
    owner_sha256: str
    journal_sha256: str
    seed_index: int
    direction: int
    selected_ids: tuple
    current_ids: tuple
    td_weights: tuple
    rng_before_sha256: str
    rng_after: torch.Tensor
    probs_sha256: str
    valid_at: int
    known_at: int
    adenosine: float
    ach: float

    def sha256(self):
        return data_sha256(vars(self))


@torch.no_grad()
def preview_current_seeded(core,journal,*,valid_at,known_at,adenosine=.9,ach=.2):
    if (type(valid_at) is not int or type(known_at) is not int
            or type(adenosine) not in (int,float) or not math.isfinite(adenosine)
            or not 0<=adenosine<=1 or type(ach) not in (int,float) or not math.isfinite(ach) or ach<0):
        raise ValueError("invalid bounded current-seeded scope")
    if adenosine<SWR_ADENOSINE_THRESHOLD or ach>SWR_ACH_MAX:
        raise ValueError("native SWR chemistry gate not admitted")
    hippo=core.life.hippo;h=hippo.episodic
    if (type(h) is not Hippocampus or h.w_ca3.device.type!="cpu" or not 1<=len(h.episodes)<=128
            or core._evaluation_depth or not core.learning_enabled or h.cfg.n_ca3>256
            or getattr(h._prepare_swr_replay,"__func__",None) is not Hippocampus._prepare_swr_replay
            or getattr(h.swr_replay,"__func__",None) is not Hippocampus.swr_replay
            or h._rng.device.type!="cpu"):
        raise ValueError("bounded exact native SWR receiver required")
    before=data_sha256(core.export_runtime_state());journal.validate_owner(hippo)
    ledger=VersionLedger()
    for r in journal.versions:ledger.append(r)
    by_id={b.native_episode_id:r for r,b in zip(journal.versions,journal.bindings,strict=True)}
    actual=[ep[5] for ep in h.episodes if len(ep)>5 and valid_language_replay_payload(ep[5])]
    if len(actual)!=len(h.episodes) or len({x.get("dht_episode_id") for x in actual})!=len(actual) or any(x.get("dht_episode_id") not in by_id for x in actual):
        raise ValueError("unbound or malformed native resident")
    ids=[p["dht_episode_id"] for p in actual]
    current={}
    for eid,r in by_id.items():
        res=ledger.lookup(r.semantic_key,valid_at=valid_at,known_at=known_at)
        current[eid]=res["status"]=="current" and res["version_ids"]==(r.version_id,)
    mask=torch.tensor([current[eid] for eid in ids],dtype=torch.bool)
    if not bool(mask.any()):raise ValueError("no current resident")
    # Same actual native preparation function and identical current seed
    # probability normalization as V31 wrapper. No state/RNG mutation.
    _,errs,epochs,interleaved,probs,k=h._prepare_swr_replay(True)
    if k<=0:raise ValueError("empty native replay window")
    adjusted=probs*mask;total=adjusted.sum()
    if not torch.isfinite(total) or float(total)<=0:raise RuntimeError("invalid current-version SWR seed mass")
    adjusted=adjusted/total
    rng_before=h._rng.get_state().clone()
    clone=torch.Generator(device="cpu");clone.set_state(rng_before)
    seed=int(torch.multinomial(adjusted,1,generator=clone).item())
    direction,indices=_swr_window(seed,k,len(ids),"auto",errs)
    selected=tuple(ids[i] for i in indices);eligible=tuple(eid for eid in selected if current[eid])
    if not eligible:raise RuntimeError("current seed has no eligible member")
    td=tuple((ids[i],float(h.episodes[i][3]*(.88**n))) for n,i in enumerate(indices))
    if data_sha256(core.export_runtime_state())!=before or not torch.equal(h._rng.get_state(),rng_before):
        raise RuntimeError("planning mutated native owner or RNG")
    return SelectionReceipt(before,journal.sha256(),seed,direction,selected,eligible,td,
                            data_sha256(rng_before),clone.get_state().clone(),data_sha256(adjusted),
                            valid_at,known_at,float(adenosine),float(ach))


@torch.no_grad()
def execute_selected_current(core,journal,receipt,*,expected_sha256,chosen):
    if (type(receipt) is not SelectionReceipt or receipt.sha256()!=expected_sha256 or journal.sha256()!=receipt.journal_sha256
            or type(chosen) is not int or chosen not in receipt.current_ids):
        raise ValueError("altered or ineligible selection receipt")
    saved=core.export_runtime_state()
    if data_sha256(saved)!=receipt.owner_sha256:raise ValueError("stale native owner before actual replay")
    # Independently re-derive plan before writing, preventing stale/forged
    # receipt even if caller has recomputed an external digest.
    actual_plan=preview_current_seeded(core,journal,valid_at=receipt.valid_at,known_at=receipt.known_at,adenosine=receipt.adenosine,ach=receipt.ach)
    if actual_plan.sha256()!=expected_sha256:raise ValueError("native plan derivation mismatch")
    try:
        actual=run_native_sleep_window(core,journal,valid_at=receipt.valid_at,known_at=receipt.known_at,policy="matched_seeded",allow_ids=(chosen,),
                                      adenosine=receipt.adenosine,ach=receipt.ach)
        h=core.life.hippo.episodic
        if (tuple(actual["selected_ids"])!=receipt.selected_ids or actual["writer_calls"]!=1
                or actual["stats"]["apical_replay_updates"]!=1
                or tuple((r["native_episode_id"],r["td_weight"]) for r in actual["rows"])!=receipt.td_weights
                or h._last_replay_dir!=("reverse" if receipt.direction==-1 else "forward")
                or not torch.equal(h._rng.get_state(),receipt.rng_after)
                or any(r["writer_called"] and (r["native_episode_id"]!=chosen or not r["current"]) for r in actual["rows"])):
            raise RuntimeError("predicted selection differs from actual native replay")
    except BaseException:
        core.load_runtime_state(saved,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=receipt.owner_sha256:raise RuntimeError("selection failure rollback failed")
        raise
    return actual

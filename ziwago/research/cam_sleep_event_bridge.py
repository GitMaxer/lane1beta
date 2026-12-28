"""Attested readout-only compression at actual physiological native SWR callbacks.
Never invents mesh eligibility, events, terminal episode ownership or extra ticks.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch

_SCOPE=ContextVar("cam_sleep_event_bridge",default=None)

@dataclass(frozen=True)
class EpisodeEvents:
    payload_sha256:str
    address_id:str
    episode_id:int
    chronology:tuple
    event_indices:tuple

@dataclass(frozen=True,eq=False)
class SleepEventIndex:
    owner:object
    namespace:str
    source_sha256:str
    bank_sha256:str
    bindings:tuple

def bind_sleep_events(core,*,chronology,gate_rows,bank_sha256,anchor_sha256,source_sha256,namespace,disposable=False):
    from .cam_stepwise import _identity
    from .cam_replay_codec import resolve_event_bank
    from .cam_context import capture_dht_address
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.memory.hippocampus import _episode_chronology,valid_language_replay_payload
    if (disposable is not True or core._evaluation_depth or core.life.training_active or _identity(core)!=anchor_sha256
        or runtime_source_sha256()!=source_sha256 or type(namespace) is not str or not namespace
        or not 1<=len(chronology)<=128):
        raise ValueError("Exact bounded disposable sleep source attestation")
    loop=core.spiking_language_loop;owner=core.life.hippo.episodic
    bank=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,bank_sha256)
    bytick={e["tick_ids"][-1]:i for i,e in enumerate(bank)}
    if len(bytick)!=len(bank):raise ValueError("Duplicate physical event source")
    bound=set();bindings=[]
    for p,r in enumerate(chronology):
        if r["pair_index"]!=p or not r["stored"]:raise ValueError("Actual terminal episode required")
        found=[(i,e) for i,e in enumerate(owner.episodes) if _episode_chronology(e)==r["chronology"]]
        if len(found)!=1:raise ValueError("Missing or contested actual source resident")
        row,ep=found[0];payload=ep[5]
        if (not valid_language_replay_payload(payload) or payload["key"]!=r["episode_key"]
            or data_sha256(payload["query"])!=r["query_sha256"] or data_sha256(list(ep[:3]))!=r["address_sha256"]):
            raise ValueError("Actual source query/terminal receipt differs")
        eid=payload.get("dht_episode_id")
        if type(eid) is not int or not owner.check_language_owner_addresses([(row,ep,eid)]).get(row):
            raise ValueError("Missing actual source DHT ownership")
        address=capture_dht_address(owner.vsa_dht,eid,owner_namespace=namespace)
        if address.status!="attested":raise ValueError("Native address absent")
        indices=[]
        for g in gate_rows:
            if g["pair_index"]!=p or g["native_tick"] not in bytick:continue
            i=bytick[g["native_tick"]];e=bank[i];pos=g["position"];targets=payload["target_ids"]
            if (i in bound or type(pos) is not int or not 0<=pos<len(targets)
                or e["target"]!=g["target"] or e["target"]!=int(targets[pos])
                or e["tick_ids"][-1]!=g["native_tick"] or not r["chronology"]["tick"]<e["tick_ids"][0]<=e["tick_ids"][-1]<=r["terminal_tick"]
                or e["feature_sha256"]!=data_sha256(torch.tensor(g["actual_read"],dtype=torch.float32))
                or e["logits_sha256"]!=g["raw_logits_sha256"] or not g["actual_projector_write"]):
                raise ValueError("Actual local source writer does not belong to terminal episode")
            indices.append(i);bound.add(i)
        if indices:bindings.append(EpisodeEvents(data_sha256(payload),address.address_id,eid,tuple(sorted(r["chronology"].items())),tuple(indices)))
    if bound!=set(range(len(bank))) or len({b.payload_sha256 for b in bindings})!=len(bindings):raise ValueError("Unbound or duplicate actual source event")
    if _identity(core)!=anchor_sha256:raise RuntimeError("Read-only source binding mutated owner")
    return SleepEventIndex(owner,namespace,source_sha256,bank_sha256,tuple(bindings))

def _loop_protected(loop):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([loop.temporal_encoder,loop.mesh_vector_encoder,list(loop.token_ids),dict(loop.token_to_col),loop.cam_event_replay_bank])

@contextmanager
def sleep_event_trial(wrapper,*,index,mode,anchor_sha256,source_sha256,budget=16,gain=1.,sham_plan=None,disposable=False):
    from .cam_stepwise import _identity
    from .cam_physical_swr import _SCOPE as physical
    from .cam_replay_codec import resolve_event_bank
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    core=wrapper.core_organism;loop=core.spiking_language_loop;p=physical.get()
    if (type(index) is not SleepEventIndex or index.owner is not core.life.hippo.episodic
        or mode not in ("observe","linked","sham") or type(budget) is not int or not 1<=budget<=32
        or (mode=="sham")!=(sham_plan is not None)
        or type(gain) not in (int,float) or not math.isfinite(gain) or not .1<=gain<=2.
        or disposable is not True or _SCOPE.get() is not None or p is None or p["wrapper"] is not wrapper
        or _identity(core)!=anchor_sha256 or source_sha256!=index.source_sha256 or source_sha256!=runtime_source_sha256()
        or not core.chemistry.is_awake or core.life.training_active or core._evaluation_depth or wrapper.evaluation_depth
        or getattr(loop,"decoder_axis",None) is not None or loop.mode!="normal" or not loop.learning_enabled
        or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"projector_optimizer","sgd")!="sgd"
        or getattr(loop,"projector_weight_decay",0.)!=0.):
        raise ValueError("Exact bounded physical SWR source-event replay scope required")
    require_quiescent_prediction_credit(loop,"physical SWR readout-only replay")
    bank=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,index.bank_sha256)
    if {i for b in index.bindings for i in b.event_indices}!=set(range(len(bank))):
        raise ValueError("Actual source index/owner bank mismatch")
    by={b.payload_sha256:b for b in index.bindings}
    if sham_plan is not None:
        if (type(sham_plan) is not tuple or not 1<=len(sham_plan)<=budget
            or any(type(x) is not tuple or len(x)!=2 or x[0] not in by or type(x[1]) is not int
                   or not 0<=x[1]<len(bank) or x[1] in by[x[0]].event_indices for x in sham_plan)
            or len({x[1] for x in sham_plan})!=len(sham_plan)):
            raise ValueError("Exact bounded yoked actual source replay plan required")
    rows=[];s=dict(wrapper=wrapper,core=core,index=index,bank=bank,mode=mode,budget=budget,gain=gain,
                   used=set(),seen_linked=set(),rows=rows,start=int(core.chemistry.tick),by=by,sham_plan=sham_plan)
    token=_SCOPE.set(s)
    try:
        yield rows
        if sham_plan is not None and len(s["used"])!=len(sham_plan):raise RuntimeError("Incomplete yoked actual source callback plan")
    finally:
        _SCOPE.reset(token)
        actual=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,index.bank_sha256)
        if (data_sha256(bank)!=index.bank_sha256 or data_sha256(actual)!=index.bank_sha256
            or index.owner is not core.life.hippo.episodic or runtime_source_sha256()!=source_sha256):
            raise RuntimeError("Physical SLL source bank changed")

def replay_sleep_event_if_scoped(wrapper,payload):
    s=_SCOPE.get()
    if s is None or s["wrapper"] is not wrapper:return
    from .cam_context import capture_dht_address
    from .cam_physical_swr import _SCOPE as physical
    from ziwago.memory.hippocampus import _episode_chronology
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    c=s["core"];loop=c.spiking_language_loop;h=s["index"].owner;bank=s["bank"];ch=c.chemistry;p=physical.get()
    monitor=c.life.sleep_report.get("hippocampus_swr_gate",{})
    if (c is not wrapper.core_organism or h is not c.life.hippo.episodic or p is None or p["wrapper"] is not wrapper
        or ch.phase!="nrem" or int(ch.tick)<=s["start"] or monitor.get("swr_attempt_sample_source")!="physical_tick"
        or monitor.get("swr_attempted") or c.life.training_active or c._evaluation_depth or not c.learning_enabled
        or not c.life.learning_enabled or not loop.learning_enabled or loop.mode!="normal"):
        raise RuntimeError("Actual admitted physical NREM callback required")
    found=[(j,e) for j,e in enumerate(h.episodes) if len(e)>5 and e[5] is payload]
    if len(found)!=1:raise RuntimeError("Actual SWR callback payload identity not resident")
    j,ep=found[0];digest=data_sha256(payload);binding=s["by"].get(digest)
    row=dict(tick=int(ch.tick),episode_index=j,payload_sha256=digest,mode=s["mode"],source_bound=binding is not None,
             write=False,physical_ticks=0,mesh_credit_event_ticks=0)
    if binding is None:
        row["reason"]="unbound_actual_episode";s["rows"].append(row);return
    address=capture_dht_address(h.vsa_dht,binding.episode_id,owner_namespace=s["index"].namespace)
    if (address.status!="attested" or address.address_id!=binding.address_id or payload["dht_episode_id"]!=binding.episode_id
        or _episode_chronology(ep)!=dict(binding.chronology) or not h.check_language_owner_addresses([(j,ep,binding.episode_id)]).get(j)):
        row["reason"]="stale_source_address";s["rows"].append(row);return
    candidates=[i for i in binding.event_indices if i not in s["seen_linked"]]
    if not candidates or len(s["used"])>=s["budget"]:
        row["reason"]="empty_or_budget";s["rows"].append(row);return
    def loss(i):
        e=bank[i];return float(-torch.log_softmax(e["feature"]@loop.w_projector,dim=0)[loop.token_to_col[e["target"]]])
    linked=max(candidates,key=lambda i:(loss(i),-i));selected=linked
    s["seen_linked"].add(linked)
    if s["mode"]=="sham":
        plan=s["sham_plan"];position=len(s["used"])
        if position>=len(plan) or plan[position][0]!=digest:
            raise RuntimeError("Actual SWR callback differs from yoked source plan")
        selected=plan[position][1]
    if selected in s["used"]:raise RuntimeError("Duplicate replay event in matched physical scope")
    e=bank[selected];s["used"].add(selected);row.update(linked_candidate=linked,event_index=selected,feature_sha256=e["feature_sha256"],
        source_ticks=e["tick_ids"],target=e["target"],linked=selected in binding.event_indices,
        pre_loss=loss(selected),before_W_sha256=data_sha256(loop.w_projector))
    if s["mode"]=="observe":row.update(reason="observe_only",after_W_sha256=row["before_W_sha256"]);s["rows"].append(row);return
    require_quiescent_prediction_credit(loop,"physical SWR native local readout")
    protected=_loop_protected(loop);clock=int(ch.tick);mesh_clock=int(c.moe_cortex.global_clock_tick);updates=loop.total_updates
    result=loop.learn_batch(e["feature"].unsqueeze(0),[e["target"]],token_ids=list(loop.token_ids),task_modulation=s["gain"])
    rr=result["per_position"][0]
    if (result["updated"]!=1 or rr["mesh_credit_event_ticks"]!=0 or loop.total_updates!=updates+1
        or int(ch.tick)!=clock or int(c.moe_cortex.global_clock_tick)!=mesh_clock or _loop_protected(loop)!=protected):
        raise RuntimeError("Physical SWR readout changed unrelated state/physical time")
    row.update(reason="native_readout_only",write=True,actual_loss=rr["loss"],actual_applied_norm=rr["readout_applied_delta_norm"],
               after_W_sha256=data_sha256(loop.w_projector))
    s["rows"].append(row)

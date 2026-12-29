"""Experimental native pre-grid sensory cue ownership and read-only completion.

Actual learning step stores its observed input/EC/DG/CA3 writer pattern through
native store_episode, then binds a typed owner-side input anchor to the native
DHT address and actual row digest. No language payload or inferred chronology.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar("cam_sensory_anchor_trial",default=None)
_FORMAT="cam.sensory-anchor.v1"
_MAX=64


@dataclass(frozen=True)
class SensoryPolicy:
    mode:str="raw_scan"
    threshold:float=.8
    margin:float=.1
    fallback:str="centered"
    projection_fraction:float=.5
    modal_weights:tuple=(1.,0.,0.,0.)
    geometry_kind:str="relative"
    geometry_threshold:float=.5
    radial_kind:str="nearest"
    radial_limit:float=.5
    pair_kind:str="mean"
    pair_agreement:float=0.
    pair_view_floor:float=.4
    energy_kind:str="cosine"
    energy_radius:float=.5
    energy_ratio:float=.65
    energy_conflict:float=0.
    energy_view_cap:float=2.
    energy_noise_limit:float=2.
    triplet_kind:str="all_three"
    triplet_excess:float=.1
    triplet_alt_radius:float=.5
    triplet_alt_ratio:float=.65
    def __post_init__(self):
        from .cam_sensory_modal_fusion import valid_weights
        from .cam_sensory_geometry import KINDS
        from .cam_sensory_radial import RADIAL_KINDS
        from .cam_sensory_pair import PAIR_KINDS
        from .cam_sensory_pair_energy import ENERGY_KINDS
        from .cam_sensory_triplet import TRIPLET_KINDS
        if (self.mode not in ("observe","native","centered","raw_scan","grid_scan","dht_raw","certified_raw","raw_scan_only","modal_observe","modal_fusion","geometry_observe","geometry_admit","radial_observe","radial_admit","pair_observe","pair_admit","pair_energy_observe","pair_energy_admit","triplet_observe","triplet_admit")
            or not valid_weights(self.modal_weights)
            or self.geometry_kind not in KINDS
            or type(self.geometry_threshold) not in (int,float) or not math.isfinite(self.geometry_threshold)
            or not 0<=self.geometry_threshold<=2
            or self.radial_kind not in RADIAL_KINDS
            or type(self.radial_limit) not in (int,float) or not math.isfinite(self.radial_limit)
            or not 0<=self.radial_limit<=2
            or self.pair_kind not in PAIR_KINDS
            or type(self.pair_agreement) not in (int,float) or not math.isfinite(self.pair_agreement) or not -1<=self.pair_agreement<=1
            or type(self.pair_view_floor) not in (int,float) or not math.isfinite(self.pair_view_floor) or not 0<=self.pair_view_floor<=1
            or self.energy_kind not in ENERGY_KINDS
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in
                   (self.energy_radius,self.energy_ratio,self.energy_conflict,self.energy_view_cap,self.energy_noise_limit))
            or not 0<=self.energy_radius<=10 or not 0<=self.energy_ratio<=1
            or not -4<=self.energy_conflict<=4 or not 0<=self.energy_view_cap<=10 or not 0<=self.energy_noise_limit<=10
            or self.triplet_kind not in TRIPLET_KINDS
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in
                   (self.triplet_excess,self.triplet_alt_radius,self.triplet_alt_ratio))
            or not 0<=self.triplet_excess<=2 or not 0<=self.triplet_alt_radius<=10 or not 0<=self.triplet_alt_ratio<=1
            or (self.mode in ("geometry_admit","radial_admit","pair_admit","pair_energy_admit","triplet_admit") and self.margin<.005)
            or self.fallback not in ("centered","native")
            or type(self.threshold) not in (int,float) or not math.isfinite(self.threshold) or not 0<=self.threshold<=1
            or type(self.margin) not in (int,float) or not math.isfinite(self.margin) or not 0<=self.margin<=2
            or type(self.projection_fraction) not in (int,float) or not math.isfinite(self.projection_fraction)
            or not .1<=self.projection_fraction<=.9):
            raise ValueError("Invalid sensory completion policy")


def _unstacked():
    from .cam_policy import _ACTIVE as fixed
    from .cam_adaptive_ca3 import _ACTIVE as adaptive
    from .cam_ca3_bitguard import _ACTIVE as bitguard
    return all(x.get() is None for x in (_SCOPE,fixed,adaptive,bitguard))


@contextmanager
def sensory_write_trial(owner,*,namespace,count,disposable=False):
    from ziwago.memory.hippocampus import Hippocampus
    if (type(owner) is not Hippocampus or not _unstacked() or disposable is not True
        or type(namespace) is not str or not namespace.strip() or type(count) is not int or not 1<=count<=_MAX
        or type(owner.episodes) is not list or owner.episodes or owner.vsa_dht.episodes_vsa
        or getattr(owner,"cam_sensory_anchors",None) is not None
        or owner.max_episodes<count or owner.vsa_dht.shard_capacity<count):
        raise ValueError("Exact empty bounded disposable sensory owner required")
    owner.cam_sensory_anchors={}
    report=[];s=dict(owner=owner,mode="write",namespace=namespace,count=count,report=report)
    token=_SCOPE.set(s)
    try:
        yield report
        if len(report)!=count:raise RuntimeError("Incomplete actual sensory write trial")
    finally:_SCOPE.reset(token)


def _eligible(owner):
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_context import capture_dht_address
    ledger=getattr(owner,"cam_sensory_anchors",None)
    if type(ledger) is not dict or not 1<=len(ledger)<=_MAX or type(owner.episodes) is not list or len(owner.episodes)>_MAX:
        raise ValueError("Bounded native sensory ledger required")
    digests={}
    for i,row in enumerate(owner.episodes):digests.setdefault(data_sha256(row),[]).append(i)
    active={};rejected=[]
    for eid,entry in ledger.items():
        try:
            if type(eid) is not int or type(entry) is not dict or entry.get("format")!=_FORMAT:raise ValueError("type")
            matches=digests.get(entry["row_sha256"],[])
            if len(matches)!=1:raise ValueError("row_missing_or_ambiguous")
            receipt=capture_dht_address(owner.vsa_dht,eid,owner_namespace=entry["namespace"])
            if receipt.status!="attested" or receipt.address_id!=entry["address_id"]:raise ValueError("stale_dht_address")
            raw=entry["input"]
            if (type(raw) is not torch.Tensor or raw.device.type!="cpu" or raw.dtype!=torch.float32
                or tuple(raw.shape)!=(owner.cfg.n_ec,) or not bool(torch.isfinite(raw).all())
                or not bool(raw.double().norm()>0) or data_sha256(raw)!=entry["input_sha256"]):
                raise ValueError("input_identity")
            row=owner.episodes[matches[0]]
            if data_sha256(row[2])!=entry["ca3_writer_sha256"]:raise ValueError("writer_identity")
            active[eid]=(matches[0],entry,data_sha256(entry))
        except (KeyError,ValueError,TypeError,RuntimeError,OverflowError) as exc:
            rejected.append(dict(eid=str(eid),reason=str(exc)))
    return active,rejected


@contextmanager
def sensory_read_trial(owner,policy,*,disposable=False,manifest=None,expected_manifest_sha256=None):
    from ziwago.memory.hippocampus import Hippocampus
    if (type(owner) is not Hippocampus or type(policy) is not SensoryPolicy or not _unstacked() or disposable is not True):
        raise ValueError("Explicit disposable sensory read scope required")
    if (manifest is None)!=(expected_manifest_sha256 is None):
        raise ValueError("Both independent sensory manifest and SHA256 required")
    if manifest is not None:
        from .cam_sensory_manifest import verify_sensory_owner_manifest
        verify_sensory_owner_manifest(owner,manifest,expected_manifest_sha256=expected_manifest_sha256,disposable=disposable)
    active,rejected=_eligible(owner)
    index=None
    if policy.mode=="certified_raw" and active:
        from .cam_certified_anchor import CertifiedAnchorIndex
        index=CertifiedAnchorIndex({eid:entry["input"] for eid,(_,entry,_) in active.items()},
                                   fraction=policy.projection_fraction)
    geometry=None
    if policy.mode in ("geometry_observe","geometry_admit","radial_observe","radial_admit","pair_observe","pair_admit","pair_energy_observe","pair_energy_admit","triplet_observe","triplet_admit"):
        from .cam_sensory_geometry import AnchorGeometry
        geometry=AnchorGeometry(owner,active)
    energy=None
    if policy.mode in ("pair_energy_observe","pair_energy_admit"):
        from .cam_sensory_pair_energy import PairEnergyIndex
        energy=PairEnergyIndex(geometry)
    triplet_index=None
    if policy.mode in ("triplet_observe","triplet_admit"):
        from .cam_sensory_triplet import TripletIndex
        triplet_index=TripletIndex(geometry)
    report=[];s=dict(owner=owner,mode="read",policy=policy,report=report,active=active,rejected=rejected,
                     bank_id=id(owner.episodes),ledger_id=id(owner.cam_sensory_anchors),certified_index=index,geometry_index=geometry,pair_group=None,energy_index=energy,triplet_index=triplet_index)
    token=_SCOPE.set(s)
    try:yield report
    finally:_SCOPE.reset(token)


def sensory_preflight(owner,ec_in,learn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from .cam_policy import _ACTIVE as fixed
    from .cam_adaptive_ca3 import _ACTIVE as adaptive
    from .cam_ca3_bitguard import _ACTIVE as bitguard
    if any(x.get() is not None for x in (fixed,adaptive,bitguard)):
        raise RuntimeError("No stacked sensory read control")
    pair_mode=s["mode"]=="read" and s["policy"].mode in ("pair_observe","pair_admit","pair_energy_observe","pair_energy_admit","triplet_observe","triplet_admit")
    if pair_mode:
        from .cam_sensory_pair import preflight,invalidate
        preflight(s,owner)
    if (ec_in.device.type!="cpu" or ec_in.dtype!=torch.float32 or tuple(ec_in.shape)!=(1,owner.cfg.n_ec)
        or not bool(torch.isfinite(ec_in).all()) or not bool(ec_in.double().norm()>0)):
        if pair_mode:invalidate(s)
        raise ValueError("One finite nonzero native FP32 sensory input required")
    if s["mode"]=="write":
        if (not learn or len(s["report"])>=s["count"] or len(owner.episodes)!=len(s["report"])
            or len(owner.vsa_dht.episodes_vsa)!=len(s["report"])
            or len(owner.cam_sensory_anchors)!=len(s["report"])):
            raise RuntimeError("Sensory write scope requires exact next physical observation")
        return (s,int(owner.n_stored))
    if learn or id(owner.episodes)!=s["bank_id"] or id(owner.cam_sensory_anchors)!=s["ledger_id"]:
        if pair_mode:invalidate(s)
        raise RuntimeError("Sensory read scope forbids learning or bank replacement")
    return (s,None)


def sensory_write_after_native(owner,scope,raw_input,ec,dg,ca3,mismatch):
    if scope is None or scope[0]["mode"]!="write":return
    s,before_count=scope
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_context import capture_dht_address
    if owner.n_stored!=before_count+1:
        raise RuntimeError("No actual informative native CA3 writer event")
    old=set(owner.vsa_dht.episodes_vsa);before=len(owner.episodes)
    if not owner.store_episode(ec,dg,ca3,float(mismatch),max(0.,min(1.,float(mismatch)))):
        raise RuntimeError("Actual native sensory store failed")
    ids=set(owner.vsa_dht.episodes_vsa)-old
    if len(ids)!=1 or len(owner.episodes)!=before+1:raise RuntimeError("Sensory native DHT store receipt missing")
    eid=next(iter(ids));row=owner.episodes[-1]
    dht_receipt=capture_dht_address(owner.vsa_dht,eid,owner_namespace=s["namespace"])
    if dht_receipt.status!="attested" or data_sha256(row[2])!=data_sha256(ca3.detach().clone()):
        raise RuntimeError("Sensory native CA3 writer/address mismatch")
    anchor=raw_input.detach().flatten().clone()
    entry=dict(format=_FORMAT,namespace=s["namespace"],address_id=dht_receipt.address_id,tick=int(owner.tick_n),
               row_sha256=data_sha256(row),ca3_writer_sha256=data_sha256(row[2]),input_sha256=data_sha256(anchor),input=anchor)
    owner.cam_sensory_anchors[eid]=entry
    s["report"].append(dict(eid=eid,row_index=before,**{k:v for k,v in entry.items() if k!="input"},
                            anchor_bytes=anchor.numel()*anchor.element_size(),writer_count=owner.n_stored))


def _cos(a,b):
    av=a.detach().double().flatten();bv=b.detach().double().flatten()
    denom=float(av.norm()*bv.norm())
    if not math.isfinite(denom) or denom<=0:return -1.
    v=float(torch.dot(av,bv))/denom
    if not math.isfinite(v):return -1.
    return max(-1.,min(1.,v))


def _rank(scores,ids):
    return sorted(((eid,scores[eid]) for eid in ids),key=lambda x:(-x[1],x[0]))


def select_ranked(ranks,policy):
    if not ranks:return None
    eid,score=ranks[0]
    # A shortlist cannot manufacture certainty from an absent runner-up.
    if len(ranks)<2:return None
    if score<policy.threshold or score<=ranks[1][1] or score-ranks[1][1]<policy.margin:return None
    return eid


def sensory_read_if_scoped(owner,scope,raw_input,ec,dg,ca3,native_output):
    if scope is None or scope[0]["mode"]!="read":return native_output
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_context import capture_dht_address
    s=scope[0];policy=s["policy"];active=s["active"]
    raw_bits=(owner._binarize(ca3)>0).float().reshape(native_output.shape)
    certificate=None;modalities=None;geometry=None;radial=None;pair_current=None;pair=None;triplet_current=None;triplet=None
    if policy.mode in ("triplet_observe","triplet_admit"):
        from .cam_sensory_triplet import triplet_snapshot,choose_triplet
        triplet_current,triplet=triplet_snapshot(s,owner,raw_input)
        ranks={policy.mode:triplet_current["ranks"]};dht=None
        chosen=choose_triplet(triplet,policy) if policy.mode=="triplet_admit" else None
    elif policy.mode in ("pair_observe","pair_admit","pair_energy_observe","pair_energy_admit"):
        from .cam_sensory_pair import pair_snapshot,choose_pair
        pair_current,pair=pair_snapshot(s,owner,raw_input)
        ranks={policy.mode:pair_current["ranks"]};dht=None
        chosen=choose_pair(pair,policy) if policy.mode=="pair_admit" else None
        if policy.mode=="pair_energy_admit":
            from .cam_sensory_pair_energy import choose_energy
            chosen=choose_energy(pair,policy)
    elif policy.mode in ("geometry_observe","geometry_admit","radial_observe","radial_admit"):
        from .cam_sensory_geometry import geometry_choose
        ranked,geometry=s["geometry_index"].scan(owner,raw_input)
        ranks={policy.mode:ranked};dht=None
        chosen=geometry_choose(ranked,geometry,policy) if policy.mode=="geometry_admit" else None
        if policy.mode in ("radial_observe","radial_admit"):
            from .cam_sensory_radial import radial_choose
            radial=s["geometry_index"].radial(ranked,geometry)
            if policy.mode=="radial_admit":chosen=radial_choose(ranked,geometry,radial,policy)
    elif policy.mode in ("modal_observe","modal_fusion"):
        from .cam_sensory_modal_fusion import observed_modal_scores,rank_modal
        modalities=observed_modal_scores(raw_input,ec,dg,ca3,active,owner.episodes)
        ranks={policy.mode:rank_modal(modalities,policy.modal_weights)}
        dht=None
        chosen=select_ranked(ranks[policy.mode],policy) if policy.mode=="modal_fusion" else None
    elif policy.mode=="certified_raw":
        # The certified path actually bypasses the exhaustive raw/grid and
        # native DHT diagnostic scans. It evaluates exact cosine only for
        # candidates the conservative decision bounds do not exclude.
        index=s["certified_index"];dht=None;chosen=None
        if index is None:
            certificate=dict(reason="no_eligible_anchors",eligible=0,exact_evaluations=0,bound_evaluations=0)
        else:
            try:
                if any(owner.cam_sensory_anchors.get(eid) is not active[eid][1]
                       or active[eid][1].get("input") is not ref
                       for eid,ref in zip(index.ids,index.vectors)):
                    raise RuntimeError("Raw anchor owner replaced")
                chosen,certificate=index.search(raw_input,threshold=policy.threshold,margin=policy.margin)
            except RuntimeError as exc:
                certificate=dict(reason="stale_index_abstention",detail=str(exc),eligible=len(active),
                                 exact_evaluations=0,bound_evaluations=0)
        ranks=dict(certified_raw=certificate.get("evaluated_scores",[]))
    elif policy.mode=="raw_scan_only":
        # Fair exact full raw scan control; no unrelated grid/DHT diagnostics.
        raw_scores={eid:_cos(raw_input,entry["input"]) for eid,(_,entry,_) in active.items()}
        ranks=dict(raw_scan_only=_rank(raw_scores,active));dht=None
        chosen=select_ranked(ranks[policy.mode],policy)
    else:
        raw_scores={};grid_scores={}
        for eid,(i,entry,_) in active.items():
            raw_scores[eid]=_cos(raw_input,entry["input"])
            grid_scores[eid]=_cos(ec,owner.episodes[i][0])
        # Actual native DHT retrieval on native current observed modalities; not a
        # target injection. Fixed mismatch probe setting avoids feedback leakage.
        nxt_context=.7*owner._context_ema+.3*ec.detach().mean(0)
        codes=owner.modality_codes(ec,dg,ca3,context=nxt_context)
        dht=owner.vsa_dht.retrieve_multiprobe(codes,ca1_mismatch=.25,top_k=8)
        dht_ids=[eid for eid in dht["top_episode_ids"] if eid in active]
        ranks=dict(raw_scan=_rank(raw_scores,active),grid_scan=_rank(grid_scores,active),dht_raw=_rank(raw_scores,dht_ids))
        chosen=select_ranked(ranks[policy.mode],policy) if policy.mode in ranks else None
    output=native_output if policy.mode in ("native","observe","modal_observe","geometry_observe","radial_observe") or policy.fallback=="native" else raw_bits
    source="native" if output is native_output else "centered_cue"
    if policy.mode=="centered":output=raw_bits;source="centered_cue"
    if chosen is not None:
        i,entry,pinned_entry=active[chosen];row=owner.episodes[i]
        address=capture_dht_address(owner.vsa_dht,chosen,owner_namespace=entry["namespace"])
        if (address.address_id!=entry["address_id"] or data_sha256(row)!=entry["row_sha256"]
            or data_sha256(entry)!=pinned_entry or data_sha256(entry["input"])!=entry["input_sha256"]):
            chosen=None
        else:
            output=(owner._binarize(row[2])>0).float().reshape(native_output.shape);source="attested_sensory_episode"
    row=dict(tick=int(owner.tick_n),source=source,chosen_eid=chosen,
        eligible_ids=sorted(active),rejected=s["rejected"],ranks=ranks,dht=dht,
        input_sha256=data_sha256(raw_input.detach().flatten()),native_bits=native_output.flatten().int().tolist(),
        raw_bits=raw_bits.flatten().int().tolist(),returned_bits=output.flatten().int().tolist(),
        output_sha256=data_sha256(output),target_blind=True)
    if geometry is not None:
        row["geometry"]=geometry
        row["geometry_witness"]=raw_input.detach().flatten().cpu().tolist()
    if radial is not None:row["radial"]=radial
    if pair_current is not None:
        row["pair_current"]=pair_current
        row["pair_witness"]=raw_input.detach().flatten().cpu().tolist()
        row["pair"]=pair
    if triplet_current is not None:
        row["triplet_current"]=triplet_current
        row["triplet_witness"]=raw_input.detach().flatten().cpu().tolist()
        row["triplet"]=triplet
    if certificate is not None:row["certificate"]=certificate
    if modalities is not None:
        row["modalities"]=modalities
        row["modal_witness"]={k:v.detach().flatten().cpu().tolist() for k,v in (("input",raw_input),("ec",ec),("dg",dg),("ca3",ca3))}
    s["report"].append(row)
    return output
